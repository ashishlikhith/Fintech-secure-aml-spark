"""Build strictly causal AML behavioral and graph-motif features using DuckDB SQL."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

from pipeline.config import (
    CLEAN_PARQUET_PATH,
    FEATURES_PARQUET_PATH,
    PROCESSED_DIR,
    ensure_dirs,
)
from pipeline.ingest import connect_duckdb


def build_features(
    clean_parquet: Path = CLEAN_PARQUET_PATH,
    features_parquet: Path = FEATURES_PARQUET_PATH,
    work_dir: Path | None = None,
    keep_intermediates: bool = False,
) -> Path:
    """Compute leak-free causal features on all transactions via staged DuckDB Parquet writes."""
    ensure_dirs()
    tmp_dir = work_dir or (PROCESSED_DIR / "_feat_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    sender_pq = tmp_dir / "sender_feats.parquet"
    recv_pq = tmp_dir / "recv_feats.parquet"
    pair_pq = tmp_dir / "pair_feats.parquet"
    inflow_idx_pq = tmp_dir / "inflow_idx.parquet"
    outflow_idx_pq = tmp_dir / "outflow_idx.parquet"
    rev_idx_pq = tmp_dir / "rev_idx.parquet"

    con = connect_duckdb()
    total_started = perf_counter()

    # Stage 1: Sender behavioral history + exact causal fan-out (unique receivers prior).
    t0 = perf_counter()
    con.execute(
        f"""
        COPY (
            WITH marked AS (
                SELECT
                    tx_id,
                    sender_id,
                    receiver_id,
                    ts_epoch,
                    amt_usd,
                    pay_fmt_id,
                    CASE WHEN amt_usd >= 9000 AND amt_usd < 10000 THEN 1 ELSE 0 END AS near_thr,
                    CASE
                        WHEN row_number() OVER (
                            PARTITION BY sender_id, receiver_id ORDER BY ts_epoch, tx_id
                        ) = 1 THEN 1 ELSE 0
                    END AS is_new_pair
                FROM '{clean_parquet}'
            )
            SELECT
                tx_id,
                CAST(count(*) OVER w_prior AS INTEGER) AS sender_prior_tx,
                COALESCE(sum(amt_usd) OVER w_prior, 0.0) AS sender_prior_sum_usd,
                CAST(COALESCE(avg(amt_usd) OVER w_prior, 0.0) AS FLOAT) AS sender_prior_mean_usd,
                CAST(
                    LEAST(
                        GREATEST(
                            CASE
                                WHEN COALESCE(avg(amt_usd) OVER w_prior, 0.0) > 0
                                THEN amt_usd / avg(amt_usd) OVER w_prior
                                ELSE 1.0
                            END,
                            0.0
                        ),
                        1e6
                    ) AS FLOAT
                ) AS sender_amt_ratio_mean,
                CAST(
                    COALESCE(ts_epoch - lag(ts_epoch) OVER w_ord, -1) AS FLOAT
                ) AS sender_secs_prev_tx,
                CAST(count(*) OVER w_1h AS INTEGER) AS sender_tx_1h,
                CAST(count(*) OVER w_24h AS INTEGER) AS sender_tx_24h,
                CAST(COALESCE(sum(amt_usd) OVER w_24h, 0.0) AS FLOAT) AS sender_vol_24h_usd,
                CAST(COALESCE(sum(near_thr) OVER w_24h, 0) AS INTEGER) AS sender_near_thresh_24h,
                CAST(COALESCE(sum(is_new_pair) OVER w_prior, 0) AS INTEGER) AS sender_unique_recvs_prior,
                CAST(
                    CASE
                        WHEN lag(amt_usd) OVER w_ord IS NOT NULL
                         AND abs(amt_usd - lag(amt_usd) OVER w_ord) < 0.01
                        THEN 1 ELSE 0
                    END AS TINYINT
                ) AS sender_prev_same_amt,
                CAST(
                    CASE
                        WHEN lag(pay_fmt_id) OVER w_ord IS NOT NULL
                         AND pay_fmt_id != lag(pay_fmt_id) OVER w_ord
                        THEN 1 ELSE 0
                    END AS TINYINT
                ) AS sender_fmt_switch
            FROM marked
            WINDOW
                w_ord AS (PARTITION BY sender_id ORDER BY ts_epoch, tx_id),
                w_prior AS (
                    PARTITION BY sender_id ORDER BY ts_epoch, tx_id
                    ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                ),
                w_1h AS (
                    PARTITION BY sender_id ORDER BY ts_epoch
                    RANGE BETWEEN 3600 PRECEDING AND 1 PRECEDING
                ),
                w_24h AS (
                    PARTITION BY sender_id ORDER BY ts_epoch
                    RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING
                )
        ) TO '{sender_pq}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 500000)
        """
    )
    print(f"Stage 1 (sender features): {perf_counter() - t0:.2f}s")

    # Stage 2: Receiver behavioral history + exact causal fan-in (unique senders prior).
    t1 = perf_counter()
    con.execute(
        f"""
        COPY (
            WITH marked AS (
                SELECT
                    tx_id,
                    sender_id,
                    receiver_id,
                    ts_epoch,
                    amt_recv_usd,
                    CASE
                        WHEN row_number() OVER (
                            PARTITION BY receiver_id, sender_id ORDER BY ts_epoch, tx_id
                        ) = 1 THEN 1 ELSE 0
                    END AS is_new_sender
                FROM '{clean_parquet}'
            )
            SELECT
                tx_id,
                CAST(count(*) OVER w_prior AS INTEGER) AS recv_prior_tx,
                COALESCE(sum(amt_recv_usd) OVER w_prior, 0.0) AS recv_prior_sum_usd,
                CAST(COALESCE(avg(amt_recv_usd) OVER w_prior, 0.0) AS FLOAT) AS recv_prior_mean_usd,
                CAST(
                    LEAST(
                        GREATEST(
                            CASE
                                WHEN COALESCE(avg(amt_recv_usd) OVER w_prior, 0.0) > 0
                                THEN amt_recv_usd / avg(amt_recv_usd) OVER w_prior
                                ELSE 1.0
                            END,
                            0.0
                        ),
                        1e6
                    ) AS FLOAT
                ) AS recv_amt_ratio_mean,
                CAST(
                    COALESCE(ts_epoch - lag(ts_epoch) OVER w_ord, -1) AS FLOAT
                ) AS recv_secs_prev_tx,
                CAST(count(*) OVER w_1h AS INTEGER) AS recv_tx_1h,
                CAST(count(*) OVER w_24h AS INTEGER) AS recv_tx_24h,
                CAST(COALESCE(sum(amt_recv_usd) OVER w_24h, 0.0) AS FLOAT) AS recv_vol_24h_usd,
                CAST(COALESCE(sum(is_new_sender) OVER w_prior, 0) AS INTEGER) AS recv_unique_senders_prior
            FROM marked
            WINDOW
                w_ord AS (PARTITION BY receiver_id ORDER BY ts_epoch, tx_id),
                w_prior AS (
                    PARTITION BY receiver_id ORDER BY ts_epoch, tx_id
                    ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                ),
                w_1h AS (
                    PARTITION BY receiver_id ORDER BY ts_epoch
                    RANGE BETWEEN 3600 PRECEDING AND 1 PRECEDING
                ),
                w_24h AS (
                    PARTITION BY receiver_id ORDER BY ts_epoch
                    RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING
                )
        ) TO '{recv_pq}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 500000)
        """
    )
    print(f"Stage 2 (receiver features): {perf_counter() - t1:.2f}s")

    # Stage 3: Directed pair repeat history + compact ASOF lookup indexes (strictly per minute).
    t2 = perf_counter()
    con.execute(
        f"""
        COPY (
            SELECT
                tx_id,
                CAST(
                    count(*) OVER (
                        PARTITION BY sender_id, receiver_id ORDER BY ts_epoch, tx_id
                        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                    ) AS INTEGER
                ) AS pair_prior_tx,
                CAST(
                    COALESCE(
                        ts_epoch - lag(ts_epoch) OVER (
                            PARTITION BY sender_id, receiver_id ORDER BY ts_epoch, tx_id
                        ),
                        -1
                    ) AS FLOAT
                ) AS pair_secs_prev_tx
            FROM '{clean_parquet}'
        ) TO '{pair_pq}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 500000)
        """
    )
    # Inflow index keyed uniquely by (account_id, ts_epoch) for pass-through & net balance ASOF join.
    con.execute(
        f"""
        COPY (
            SELECT
                t.receiver_id AS account_id,
                t.ts_epoch,
                max(r.recv_prior_sum_usd + t.amt_recv_usd) AS cum_inflow_usd,
                max(t.amt_recv_usd) AS last_inflow_usd
            FROM '{clean_parquet}' t
            JOIN '{recv_pq}' r ON t.tx_id = r.tx_id
            GROUP BY t.receiver_id, t.ts_epoch
            ORDER BY t.receiver_id, t.ts_epoch
        ) TO '{inflow_idx_pq}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    # Outflow index keyed uniquely by (account_id, ts_epoch) for receiver-is-intermediary check.
    con.execute(
        f"""
        COPY (
            SELECT sender_id AS account_id, ts_epoch
            FROM '{clean_parquet}'
            GROUP BY sender_id, ts_epoch
            ORDER BY sender_id, ts_epoch
        ) TO '{outflow_idx_pq}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    # Reverse-pair index: (sender_id, receiver_id, ts_epoch) to detect prior B -> A transfers.
    con.execute(
        f"""
        COPY (
            SELECT receiver_id AS rev_from, sender_id AS rev_to, ts_epoch
            FROM '{clean_parquet}'
            GROUP BY receiver_id, sender_id, ts_epoch
            ORDER BY receiver_id, sender_id, ts_epoch
        ) TO '{rev_idx_pq}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    print(f"Stage 3 (pair & graph indexes): {perf_counter() - t2:.2f}s")

    # Stage 4: Join everything + calendar/currency/structuring features -> features.parquet.
    t3 = perf_counter()
    con.execute(
        f"""
        COPY (
            SELECT
                t.tx_id,
                t.ts,
                t.label,
                t.pay_fmt_id,
                t.pay_curr_id,
                t.recv_curr_id,
                CAST(LEAST(t.amt_usd, 1e15) AS FLOAT) AS amt_usd,
                CAST(ln(1.0 + GREATEST(t.amt_usd, 0.0)) AS FLOAT) AS log_amt_usd,
                CAST(CASE WHEN t.pay_curr_id != t.recv_curr_id THEN 1 ELSE 0 END AS TINYINT) AS is_cross_currency,
                CAST(CASE WHEN t.from_bank != t.to_bank THEN 1 ELSE 0 END AS TINYINT) AS is_cross_bank,
                CAST(CASE WHEN t.sender_id = t.receiver_id THEN 1 ELSE 0 END AS TINYINT) AS is_self_transfer,
                CAST(CASE WHEN t.amt_usd >= 9000 AND t.amt_usd < 10000 THEN 1 ELSE 0 END AS TINYINT) AS is_near_threshold_usd,
                CAST(CASE WHEN t.amt_usd >= 1000 AND t.amt_usd < 50000 THEN 1 ELSE 0 END AS TINYINT) AS is_structuring_band_usd,
                CAST(
                    CASE
                        WHEN t.amt_usd >= 100 AND abs(t.amt_usd - round(t.amt_usd, -2)) < 1.0
                        THEN 1 ELSE 0
                    END AS TINYINT
                ) AS is_round_amount_usd,
                CAST(sin(2.0 * pi() * (hour(t.ts) + minute(t.ts) / 60.0) / 24.0) AS FLOAT) AS hour_sin,
                CAST(cos(2.0 * pi() * (hour(t.ts) + minute(t.ts) / 60.0) / 24.0) AS FLOAT) AS hour_cos,
                CAST(CASE WHEN dayofweek(t.ts) IN (0, 6) THEN 1 ELSE 0 END AS TINYINT) AS is_weekend,
                s.sender_prior_tx,
                s.sender_prior_mean_usd,
                s.sender_amt_ratio_mean,
                s.sender_secs_prev_tx,
                s.sender_tx_1h,
                s.sender_tx_24h,
                s.sender_vol_24h_usd,
                s.sender_near_thresh_24h,
                s.sender_unique_recvs_prior,
                s.sender_prev_same_amt,
                s.sender_fmt_switch,
                r.recv_prior_tx,
                r.recv_prior_mean_usd,
                r.recv_amt_ratio_mean,
                r.recv_secs_prev_tx,
                r.recv_tx_1h,
                r.recv_tx_24h,
                r.recv_vol_24h_usd,
                r.recv_unique_senders_prior,
                p.pair_prior_tx,
                p.pair_secs_prev_tx,
                CAST(CASE WHEN rev.ts_epoch IS NOT NULL THEN 1 ELSE 0 END AS TINYINT) AS is_reciprocal_prior,
                CAST(COALESCE(t.ts_epoch - rev.ts_epoch, -1) AS FLOAT) AS reciprocal_secs_ago,
                CAST(COALESCE(t.ts_epoch - inf.ts_epoch, -1) AS FLOAT) AS sender_secs_last_inflow,
                CAST(COALESCE(inf.last_inflow_usd, 0.0) AS FLOAT) AS sender_last_inflow_usd,
                CAST(
                    LEAST(
                        GREATEST(
                            CASE
                                WHEN COALESCE(inf.last_inflow_usd, 0.0) > 0
                                THEN t.amt_usd / inf.last_inflow_usd
                                ELSE -1.0
                            END,
                            -1.0
                        ),
                        1e6
                    ) AS FLOAT
                ) AS sender_passthrough_ratio,
                CAST(
                    LEAST(
                        GREATEST(COALESCE(inf.cum_inflow_usd, 0.0) - s.sender_prior_sum_usd, -1e15),
                        1e15
                    ) AS FLOAT
                ) AS sender_inflow_minus_outflow_prior_usd,
                CAST(COALESCE(t.ts_epoch - outf.ts_epoch, -1) AS FLOAT) AS recv_secs_last_outflow
            FROM '{clean_parquet}' t
            JOIN '{sender_pq}' s ON t.tx_id = s.tx_id
            JOIN '{recv_pq}' r ON t.tx_id = r.tx_id
            JOIN '{pair_pq}' p ON t.tx_id = p.tx_id
            ASOF LEFT JOIN '{rev_idx_pq}' rev
              ON t.sender_id = rev.rev_from AND t.receiver_id = rev.rev_to AND t.ts_epoch > rev.ts_epoch
            ASOF LEFT JOIN '{inflow_idx_pq}' inf
              ON t.sender_id = inf.account_id AND t.ts_epoch > inf.ts_epoch
            ASOF LEFT JOIN '{outflow_idx_pq}' outf
              ON t.receiver_id = outf.account_id AND t.ts_epoch > outf.ts_epoch
            ORDER BY t.tx_id
        ) TO '{features_parquet}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 500000)
        """
    )
    con.close()
    print(f"Stage 4 (merged features.parquet): {perf_counter() - t3:.2f}s (total {perf_counter() - total_started:.2f}s)")

    if not keep_intermediates:
        for path in (sender_pq, recv_pq, pair_pq, inflow_idx_pq, outflow_idx_pq, rev_idx_pq):
            path.unlink(missing_ok=True)
        try:
            tmp_dir.rmdir()
        except OSError:
            pass
    return features_parquet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep-intermediates", action="store_true")
    args = parser.parse_args()
    build_features(keep_intermediates=args.keep_intermediates)


if __name__ == "__main__":
    main()
