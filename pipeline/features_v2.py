"""Build 11 additional strictly causal universal AML features (v2) using DuckDB.

Writes a companion ``extra_features.parquet`` keyed by ``tx_id`` so existing v1
``features.parquet`` files stay untouched for apples-to-apples comparisons.
All 11 features depend only on ``(ts_epoch, sender_id, receiver_id, amt_usd, amt_recv_usd)``
— zero bank IDs, currencies, formats, or labels.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

from pipeline.config import (
    CLEAN_PARQUET_PATH,
    EXTRA_FEATURES_PARQUET_PATH,
    FEATURES_PARQUET_PATH,
    PROCESSED_DIR,
    ensure_dirs,
)
from pipeline.ingest import connect_duckdb


def build_extra_features(
    clean_parquet: Path = CLEAN_PARQUET_PATH,
    base_features_parquet: Path = FEATURES_PARQUET_PATH,
    extra_parquet: Path = EXTRA_FEATURES_PARQUET_PATH,
    work_dir: Path | None = None,
    keep_intermediates: bool = False,
) -> Path:
    """Compute strictly causal 24h inflow/outflow, 2-hop fan-in, and burst-ratio features."""
    ensure_dirs()
    tmp_dir = work_dir or (PROCESSED_DIR / "_feat_v2_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    sender_ext_pq = tmp_dir / "sender_ext.parquet"
    recv_ext_pq = tmp_dir / "recv_ext.parquet"
    inflow_idx_pq = tmp_dir / "inflow_idx_v2.parquet"

    t_all = perf_counter()
    con = connect_duckdb()

    # Stage 1: Sender previous-tx amount ratio (strictly causal).
    t0 = perf_counter()
    con.execute(
        f"""
        COPY (
            SELECT
                tx_id,
                CAST(
                    LEAST(
                        GREATEST(
                            CASE
                                WHEN lag(amt_usd) OVER w_ord > 0
                                THEN amt_usd / lag(amt_usd) OVER w_ord
                                ELSE 1.0
                            END,
                            0.0
                        ),
                        1e4
                    ) AS FLOAT
                ) AS sender_last_amt_ratio
            FROM '{clean_parquet}'
            WINDOW w_ord AS (PARTITION BY sender_id ORDER BY ts_epoch, tx_id)
        ) TO '{sender_ext_pq}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 500000)
        """
    )
    print(f"[features_v2] Stage 1 (sender_last_amt_ratio): {perf_counter() - t0:.2f}s")

    # Stage 2: Receiver near-threshold smurfing inflows (24h) + exact cumulative inflow index.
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
                    CASE WHEN amt_recv_usd >= 9000 AND amt_recv_usd < 10000 THEN 1 ELSE 0 END AS near_thr,
                    CASE
                        WHEN row_number() OVER (
                            PARTITION BY receiver_id, sender_id ORDER BY ts_epoch, tx_id
                        ) = 1 THEN 1 ELSE 0
                    END AS is_new_sender
                FROM '{clean_parquet}'
            )
            SELECT
                tx_id,
                receiver_id,
                ts_epoch,
                CAST(COALESCE(sum(near_thr) OVER w_24h, 0) AS INTEGER) AS recv_near_thresh_24h,
                CAST(count(*) OVER w_incl AS INTEGER) AS cum_inflow_cnt,
                COALESCE(sum(amt_recv_usd) OVER w_incl, 0.0) AS cum_inflow_usd,
                CAST(COALESCE(sum(is_new_sender) OVER w_incl, 0) AS INTEGER) AS cum_unique_senders,
                CAST(COALESCE(sum(amt_recv_usd) OVER w_24h_incl, 0.0) AS DOUBLE) AS recv_vol_24h_incl
            FROM marked
            WINDOW
                w_incl AS (
                    PARTITION BY receiver_id ORDER BY ts_epoch, tx_id
                    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                ),
                w_24h AS (
                    PARTITION BY receiver_id ORDER BY ts_epoch
                    RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING
                ),
                w_24h_incl AS (
                    PARTITION BY receiver_id ORDER BY ts_epoch
                    RANGE BETWEEN 86400 PRECEDING AND CURRENT ROW
                )
        ) TO '{recv_ext_pq}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 500000)
        """
    )
    con.execute(
        f"""
        COPY (
            SELECT
                receiver_id AS account_id,
                ts_epoch,
                max(cum_inflow_cnt) AS cum_inflow_cnt,
                max(cum_inflow_usd) AS cum_inflow_usd,
                max(cum_unique_senders) AS cum_unique_senders,
                max(recv_vol_24h_incl) AS recv_vol_24h_incl
            FROM '{recv_ext_pq}'
            GROUP BY receiver_id, ts_epoch
            ORDER BY receiver_id, ts_epoch
        ) TO '{inflow_idx_pq}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    print(f"[features_v2] Stage 2 (receiver smurfing & 2-hop index): {perf_counter() - t1:.2f}s")

    # Stage 3: Strict ASOF joins (ts_epoch > inf.ts_epoch) + burst/share ratios -> extra_features.parquet.
    t2 = perf_counter()
    con.execute(
        f"""
        COPY (
            SELECT
                t.tx_id,
                CAST(COALESCE(inf.cum_inflow_cnt, 0) AS INTEGER) AS sender_inflow_count_prior,
                CAST(
                    LEAST(
                        GREATEST(
                            COALESCE(inf.cum_inflow_usd, 0.0) - COALESCE(inf24.cum_inflow_usd, 0.0),
                            0.0
                        ),
                        1e15
                    ) AS FLOAT
                ) AS sender_inflow_24h_usd,
                CAST(
                    CASE
                        WHEN (COALESCE(inf.cum_inflow_usd, 0.0) - COALESCE(inf24.cum_inflow_usd, 0.0)) > 0
                        THEN LEAST(
                            GREATEST(
                                f.sender_vol_24h_usd
                                / (COALESCE(inf.cum_inflow_usd, 0.0) - COALESCE(inf24.cum_inflow_usd, 0.0)),
                                0.0
                            ),
                            1e4
                        )
                        ELSE -1.0
                    END AS FLOAT
                ) AS sender_outflow_inflow_ratio_24h,
                CAST(COALESCE(inf.cum_unique_senders, 0) AS INTEGER) AS twohop_sender_fanin_prior,
                CAST(LEAST(GREATEST(COALESCE(inf.recv_vol_24h_incl, 0.0), 0.0), 1e15) AS FLOAT) AS twohop_sender_inflow_vol_24h,
                CAST((f.sender_tx_1h + 1.0) / (f.sender_tx_24h + 1.0) AS FLOAT) AS sender_burst_1h_to_24h,
                s.sender_last_amt_ratio,
                CAST((f.recv_tx_1h + 1.0) / (f.recv_tx_24h + 1.0) AS FLOAT) AS recv_burst_1h_to_24h,
                r.recv_near_thresh_24h,
                CAST(
                    CASE
                        WHEN f.recv_prior_tx > 0
                        THEN LEAST(GREATEST(f.recv_unique_senders_prior * 1.0 / f.recv_prior_tx, 0.0), 1.0)
                        ELSE -1.0
                    END AS FLOAT
                ) AS recv_unique_senders_ratio,
                CAST(
                    CASE
                        WHEN (f.recv_vol_24h_usd + t.amt_recv_usd) > 0
                        THEN LEAST(GREATEST(t.amt_recv_usd / (f.recv_vol_24h_usd + t.amt_recv_usd), 0.0), 1.0)
                        ELSE 1.0
                    END AS FLOAT
                ) AS recv_amt_share_24h
            FROM '{clean_parquet}' t
            JOIN '{base_features_parquet}' f ON t.tx_id = f.tx_id
            JOIN '{sender_ext_pq}' s ON t.tx_id = s.tx_id
            JOIN '{recv_ext_pq}' r ON t.tx_id = r.tx_id
            ASOF LEFT JOIN '{inflow_idx_pq}' inf
              ON t.sender_id = inf.account_id AND t.ts_epoch > inf.ts_epoch
            ASOF LEFT JOIN '{inflow_idx_pq}' inf24
              ON t.sender_id = inf24.account_id AND (t.ts_epoch - 86400) >= inf24.ts_epoch
            ORDER BY t.tx_id
        ) TO '{extra_parquet}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 500000)
        """
    )
    con.close()
    print(f"[features_v2] Stage 3 (extra_features.parquet): {perf_counter() - t2:.2f}s (total {perf_counter() - t_all:.2f}s)")

    if not keep_intermediates:
        for p in (sender_ext_pq, recv_ext_pq, inflow_idx_pq):
            p.unlink(missing_ok=True)
        try:
            tmp_dir.rmdir()
        except OSError:
            pass
    return extra_parquet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["hi_medium", "saml_d", "paysim", "all"], default="all")
    args = parser.parse_args()
    root = PROCESSED_DIR / "external"
    if args.dataset in ("hi_medium", "all"):
        print("=== extra_features: HI-Medium ===")
        build_extra_features()
    if args.dataset in ("saml_d", "all"):
        print("=== extra_features: SAML-D ===")
        d = root / "saml_d"
        build_extra_features(
            clean_parquet=d / "transactions.parquet",
            base_features_parquet=d / "features.parquet",
            extra_parquet=d / "extra_features.parquet",
            work_dir=d / "_v2_tmp",
        )
    if args.dataset in ("paysim", "all"):
        print("=== extra_features: PaySim ===")
        d = root / "paysim"
        build_extra_features(
            clean_parquet=d / "transactions.parquet",
            base_features_parquet=d / "features.parquet",
            extra_parquet=d / "extra_features.parquet",
            work_dir=d / "_v2_tmp",
        )


if __name__ == "__main__":
    main()
