"""Ingest HI-Medium_Trans.csv into clean, deduplicated ZSTD Parquet via DuckDB."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import duckdb

from pipeline.config import (
    ACCOUNTS_PARQUET_PATH,
    CLEAN_PARQUET_PATH,
    CURRENCIES,
    DUCKDB_MEMORY_LIMIT,
    DUCKDB_TEMP_DIR,
    DUCKDB_THREADS,
    EDA_OVERVIEW_JSON,
    FX_RATES_JSON,
    PAYMENT_FORMATS,
    RAW_CSV_PATH,
    RAW_PARQUET_PATH,
    TEST_NORMAL_START,
    TEST_TAIL_START,
    VAL_START,
    ensure_dirs,
)


def connect_duckdb(database: str = ":memory:") -> duckdb.DuckDBPyConnection:
    """Open a DuckDB connection tuned for out-of-core 32M-row processing."""
    con = duckdb.connect(database)
    con.execute(f"SET memory_limit='{DUCKDB_MEMORY_LIMIT}'")
    con.execute(f"SET threads={DUCKDB_THREADS}")
    con.execute(f"SET temp_directory='{DUCKDB_TEMP_DIR}'")
    con.execute("SET preserve_insertion_order=false")
    return con


def _validate_csv_header(csv_path: Path) -> list[int]:
    """Validate required IBM AMLSim columns and locate duplicate Account headers."""
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        header = next(csv.reader(handle), None)
    if not header:
        raise ValueError(f"CSV file is empty or missing a header: {csv_path}")

    lowered = [col.strip().casefold() for col in header]
    account_positions = [idx for idx, name in enumerate(lowered) if name == "account"]
    required = [
        "timestamp",
        "from bank",
        "to bank",
        "amount received",
        "receiving currency",
        "amount paid",
        "payment currency",
        "payment format",
        "is laundering",
    ]
    missing = [name for name in required if name not in lowered]
    if len(account_positions) < 2:
        missing.append("two Account columns")
    if missing:
        raise ValueError("Missing required AMLSim columns: " + ", ".join(missing))
    return account_positions


def _sql_case_mapping(col: str, values: list[str]) -> str:
    clauses = " ".join(
        f"WHEN '{val.replace(chr(39), chr(39) * 2)}' THEN {idx}"
        for idx, val in enumerate(values)
    )
    return f"CAST(CASE {col} {clauses} ELSE -1 END AS TINYINT)"


def ingest_dataset(
    csv_path: Path = RAW_CSV_PATH,
    raw_parquet: Path = RAW_PARQUET_PATH,
    clean_parquet: Path = CLEAN_PARQUET_PATH,
    accounts_parquet: Path = ACCOUNTS_PARQUET_PATH,
    fx_json: Path = FX_RATES_JSON,
    eda_json: Path = EDA_OVERVIEW_JSON,
    val_start: str = VAL_START,
    test_normal_start: str = TEST_NORMAL_START,
    test_tail_start: str = TEST_TAIL_START,
    force: bool = False,
) -> dict:
    """Validate, deduplicate, integer-encode, USD-normalize, and summarize CSV."""
    ensure_dirs()
    started = perf_counter()
    con = connect_duckdb()

    # Step 1: Parse raw CSV -> typed raw Parquet (cached for reruns).
    if force or not raw_parquet.is_file():
        if not csv_path.is_file():
            raise FileNotFoundError(f"Source CSV not found: {csv_path}")
        acct_pos = _validate_csv_header(csv_path)
        t0 = perf_counter()
        # Use positional column names so duplicate "Account" headers are always unambiguous.
        with csv_path.open(encoding="utf-8-sig", newline="") as handle:
            raw_header = next(csv.reader(handle))
        col_map = {name.strip().casefold(): f"column{i:02d}" for i, name in enumerate(raw_header)}
        col_list = [f"column{i:02d}" for i in range(len(raw_header))]
        ts_c = col_map["timestamp"]
        fb_c = col_map["from bank"]
        fa_c = col_list[acct_pos[0]]
        tb_c = col_map["to bank"]
        ta_c = col_list[acct_pos[1]]
        ar_c = col_map["amount received"]
        rc_c = col_map["receiving currency"]
        ap_c = col_map["amount paid"]
        pc_c = col_map["payment currency"]
        pf_c = col_map["payment format"]
        lb_c = col_map["is laundering"]
        columns_sql = "{" + ", ".join(f"'{c}': 'VARCHAR'" for c in col_list) + "}"

        con.execute(
            f"""
            COPY (
                SELECT
                    COALESCE(
                        try_strptime(trim({ts_c}), '%Y/%m/%d %H:%M'),
                        try_strptime(trim({ts_c}), '%Y/%m/%d %H:%M:%S'),
                        try_strptime(trim({ts_c}), '%Y-%m-%d %H:%M:%S')
                    ) AS ts,
                    trim({fb_c}) AS from_bank,
                    trim({fa_c}) AS from_acct,
                    trim({tb_c}) AS to_bank,
                    trim({ta_c}) AS to_acct,
                    try_cast(trim({ar_c}) AS DOUBLE) AS amt_recv,
                    trim({rc_c}) AS recv_curr,
                    try_cast(trim({ap_c}) AS DOUBLE) AS amt_paid,
                    trim({pc_c}) AS pay_curr,
                    trim({pf_c}) AS pay_fmt,
                    try_cast(trim({lb_c}) AS TINYINT) AS label
                FROM read_csv(
                    '{csv_path}',
                    header=false,
                    skip=1,
                    columns={columns_sql},
                    auto_detect=false
                )
            ) TO '{raw_parquet}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 500000)
            """
        )
        print(f"Parsed CSV -> {raw_parquet.name} in {perf_counter() - t0:.2f}s")
    else:
        print(f"Reusing cached {raw_parquet.name} (pass --force to re-parse CSV).")

    # Step 2: Audit raw quality (explicitly rejecting empty bank/account strings).
    t1 = perf_counter()
    valid_cond = """
        ts IS NOT NULL
        AND from_bank IS NOT NULL AND from_bank != ''
        AND from_acct IS NOT NULL AND from_acct != ''
        AND to_bank IS NOT NULL AND to_bank != ''
        AND to_acct IS NOT NULL AND to_acct != ''
        AND amt_paid IS NOT NULL AND isfinite(amt_paid) AND amt_paid >= 0
        AND amt_recv IS NOT NULL AND isfinite(amt_recv) AND amt_recv >= 0
        AND pay_curr IS NOT NULL AND pay_curr != ''
        AND recv_curr IS NOT NULL AND recv_curr != ''
        AND pay_fmt IS NOT NULL AND pay_fmt != ''
        AND label IN (0, 1)
    """
    audit = con.execute(
        f"""
        SELECT
            count(*) AS raw_rows,
            count(*) FILTER (WHERE NOT ({valid_cond})) AS invalid_rows,
            count(*) FILTER (WHERE ts IS NULL) AS bad_ts,
            count(*) FILTER (WHERE from_bank IS NULL OR from_bank = '' OR from_acct IS NULL OR from_acct = '') AS bad_sender,
            count(*) FILTER (WHERE to_bank IS NULL OR to_bank = '' OR to_acct IS NULL OR to_acct = '') AS bad_receiver,
            count(*) FILTER (WHERE amt_paid IS NULL OR NOT isfinite(amt_paid) OR amt_paid < 0) AS bad_amt_paid,
            count(*) FILTER (WHERE amt_recv IS NULL OR NOT isfinite(amt_recv) OR amt_recv < 0) AS bad_amt_recv,
            count(*) FILTER (WHERE label NOT IN (0, 1) OR label IS NULL) AS bad_label
        FROM '{raw_parquet}'
        """
    ).fetchone()
    audit_dict = dict(zip([d[0] for d in con.description], audit))
    print(f"Quality audit: {audit_dict} ({perf_counter() - t1:.2f}s)")

    # Step 3: Deduplicate exact 11-column rows into a clean temp table.
    t2 = perf_counter()
    con.execute(
        f"""
        CREATE TEMP TABLE deduped AS
        SELECT DISTINCT
            ts, from_bank, from_acct, to_bank, to_acct,
            amt_recv, recv_curr, amt_paid, pay_curr, pay_fmt, label
        FROM '{raw_parquet}'
        WHERE {valid_cond}
        """
    )
    clean_rows = con.execute("SELECT count(*) FROM deduped").fetchone()[0]
    audit_dict["clean_unique_rows"] = int(clean_rows)
    audit_dict["exact_duplicates_removed"] = int(
        audit_dict["raw_rows"] - audit_dict["invalid_rows"] - clean_rows
    )
    print(
        f"Deduplicated -> {clean_rows:,} unique rows "
        f"({audit_dict['exact_duplicates_removed']:,} dupes dropped) "
        f"in {perf_counter() - t2:.2f}s"
    )

    # Step 4: Derive FX rates to USD strictly from training rows (ts < val_start).
    t3 = perf_counter()
    fx_rows = con.execute(
        f"""
        SELECT 'US Dollar' AS curr, 1.0 AS per_usd, 0 AS sample_pairs
        UNION ALL
        SELECT curr, median(rate) AS per_usd, count(*) AS sample_pairs
        FROM (
            SELECT pay_curr AS curr, amt_paid / amt_recv AS rate
            FROM deduped
            WHERE ts < TIMESTAMP '{val_start}'
              AND recv_curr = 'US Dollar' AND pay_curr != 'US Dollar' AND amt_recv > 0
            UNION ALL
            SELECT recv_curr AS curr, amt_recv / amt_paid AS rate
            FROM deduped
            WHERE ts < TIMESTAMP '{val_start}'
              AND pay_curr = 'US Dollar' AND recv_curr != 'US Dollar' AND amt_paid > 0
        )
        GROUP BY curr
        ORDER BY curr
        """
    ).fetchall()
    fx_rates = {curr: float(rate) for curr, rate, _ in fx_rows}
    fx_counts = {curr: int(n) for curr, _, n in fx_rows}
    # Ensure every known currency has a rate (fallback only for tiny synthetic tests).
    for curr in CURRENCIES:
        fx_rates.setdefault(curr, 1.0)
    con.execute("CREATE TEMP TABLE fx (curr VARCHAR, per_usd DOUBLE)")
    con.executemany("INSERT INTO fx VALUES (?, ?)", list(fx_rates.items()))
    fx_json.write_text(
        json.dumps(
            {
                "fit_window": f"ts < {val_start}",
                "units_per_1_usd": fx_rates,
                "cross_currency_pair_counts": fx_counts,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(f"Fit train-only FX table ({len(fx_rates)} currencies) in {perf_counter() - t3:.2f}s")

    # Step 5: Build compact integer account lookup table.
    t4 = perf_counter()
    con.execute(
        f"""
        COPY (
            SELECT
                CAST(row_number() OVER (ORDER BY bank, acct) - 1 AS INTEGER) AS account_id,
                bank || ':' || acct AS account_key,
                bank,
                acct
            FROM (
                SELECT from_bank AS bank, from_acct AS acct FROM deduped
                UNION
                SELECT to_bank AS bank, to_acct AS acct FROM deduped
            )
        ) TO '{accounts_parquet}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    n_accounts = con.execute(f"SELECT count(*) FROM '{accounts_parquet}'").fetchone()[0]
    print(f"Wrote {accounts_parquet.name} ({n_accounts:,} accounts) in {perf_counter() - t4:.2f}s")

    # Step 6: Write canonical clean transactions.parquet sorted strictly by timestamp
    # (never by label).
    t5 = perf_counter()
    pay_fmt_expr = _sql_case_mapping("d.pay_fmt", PAYMENT_FORMATS)
    pay_curr_expr = _sql_case_mapping("d.pay_curr", CURRENCIES)
    recv_curr_expr = _sql_case_mapping("d.recv_curr", CURRENCIES)
    con.execute(
        f"""
        COPY (
            SELECT
                CAST(
                    row_number() OVER (
                        ORDER BY d.ts, s.account_id, r.account_id,
                                 d.amt_paid, d.amt_recv, d.pay_fmt, d.pay_curr, d.recv_curr
                    ) - 1 AS BIGINT
                ) AS tx_id,
                d.ts,
                CAST(epoch(d.ts) AS BIGINT) AS ts_epoch,
                s.account_id AS sender_id,
                r.account_id AS receiver_id,
                d.from_bank,
                d.to_bank,
                d.amt_paid,
                d.amt_recv,
                d.pay_curr,
                d.recv_curr,
                d.pay_fmt,
                d.amt_paid / COALESCE(fp.per_usd, 1.0) AS amt_usd,
                d.amt_recv / COALESCE(fr.per_usd, 1.0) AS amt_recv_usd,
                {pay_fmt_expr} AS pay_fmt_id,
                {pay_curr_expr} AS pay_curr_id,
                {recv_curr_expr} AS recv_curr_id,
                d.label
            FROM deduped d
            JOIN '{accounts_parquet}' s
              ON d.from_bank = s.bank AND d.from_acct = s.acct
            JOIN '{accounts_parquet}' r
              ON d.to_bank = r.bank AND d.to_acct = r.acct
            LEFT JOIN fx fp ON d.pay_curr = fp.curr
            LEFT JOIN fx fr ON d.recv_curr = fr.curr
        ) TO '{clean_parquet}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 500000)
        """
    )
    print(f"Wrote {clean_parquet.name} in {perf_counter() - t5:.2f}s")

    # Step 7: Build exact EDA overview JSON for the dashboard & reporting.
    t6 = perf_counter()
    overview = con.execute(
        f"""
        SELECT
            count(*) AS total_rows,
            sum(label) AS total_positives,
            count(*) - sum(label) AS total_negatives,
            avg(label) AS positive_rate,
            sum(amt_usd) AS total_volume_usd,
            avg(amt_usd) AS avg_amount_usd,
            median(amt_usd) AS median_amount_usd,
            min(amt_usd) AS min_amount_usd,
            max(amt_usd) AS max_amount_usd,
            min(ts) AS min_ts,
            max(ts) AS max_ts,
            count(*) FILTER (WHERE sender_id = receiver_id) AS self_transfers,
            sum(label) FILTER (WHERE sender_id = receiver_id) AS self_transfer_pos,
            count(*) FILTER (WHERE from_bank != to_bank) AS cross_bank,
            sum(label) FILTER (WHERE from_bank != to_bank) AS cross_bank_pos,
            count(*) FILTER (WHERE from_bank = to_bank) AS same_bank,
            sum(label) FILTER (WHERE from_bank = to_bank) AS same_bank_pos,
            count(*) FILTER (WHERE pay_curr != recv_curr) AS cross_currency,
            sum(label) FILTER (WHERE pay_curr != recv_curr) AS cross_currency_pos
        FROM '{clean_parquet}'
        """
    ).fetchone()
    ov_cols = [d[0] for d in con.description]
    summary = {k: (str(v) if "ts" in k else (float(v) if isinstance(v, float) else int(v or 0))) for k, v in zip(ov_cols, overview)}
    summary["unique_accounts"] = int(n_accounts)
    summary["unique_from_banks"] = int(con.execute(f"SELECT count(DISTINCT from_bank) FROM '{clean_parquet}'").fetchone()[0])
    summary["unique_to_banks"] = int(con.execute(f"SELECT count(DISTINCT to_bank) FROM '{clean_parquet}'").fetchone()[0])

    daily = [
        {"date": str(r[0]), "transactions": int(r[1]), "positives": int(r[2]), "rate": float(r[3]), "volume_usd": float(r[4])}
        for r in con.execute(
            f"""
            SELECT CAST(ts AS DATE), count(*), sum(label), avg(label), sum(amt_usd)
            FROM '{clean_parquet}' GROUP BY 1 ORDER BY 1
            """
        ).fetchall()
    ]
    by_format = [
        {"payment_format": r[0], "transactions": int(r[1]), "positives": int(r[2]), "rate": float(r[3]), "self_transfers": int(r[4]), "volume_usd": float(r[5])}
        for r in con.execute(
            f"""
            SELECT pay_fmt, count(*), sum(label), avg(label),
                   count(*) FILTER (WHERE sender_id = receiver_id), sum(amt_usd)
            FROM '{clean_parquet}' GROUP BY 1 ORDER BY 3 DESC, 2 DESC
            """
        ).fetchall()
    ]
    by_currency = [
        {"currency": r[0], "transactions": int(r[1]), "positives": int(r[2]), "rate": float(r[3]), "per_usd": float(fx_rates.get(r[0], 1.0)), "volume_usd": float(r[4])}
        for r in con.execute(
            f"""
            SELECT pay_curr, count(*), sum(label), avg(label), sum(amt_usd)
            FROM '{clean_parquet}' GROUP BY 1 ORDER BY 2 DESC
            """
        ).fetchall()
    ]
    amount_buckets = [
        {"bucket": r[0], "transactions": int(r[1]), "positives": int(r[2]), "rate": float(r[3])}
        for r in con.execute(
            f"""
            SELECT
                CASE
                    WHEN amt_usd < 100 THEN '<$100'
                    WHEN amt_usd < 1000 THEN '$100–$1k'
                    WHEN amt_usd < 9000 THEN '$1k–$9k'
                    WHEN amt_usd < 10000 THEN '$9k–$10k'
                    WHEN amt_usd < 50000 THEN '$10k–$50k'
                    WHEN amt_usd < 1000000 THEN '$50k–$1M'
                    ELSE '>=$1M'
                END AS bucket,
                count(*), sum(label), avg(label),
                CASE
                    WHEN amt_usd < 100 THEN 1
                    WHEN amt_usd < 1000 THEN 2
                    WHEN amt_usd < 9000 THEN 3
                    WHEN amt_usd < 10000 THEN 4
                    WHEN amt_usd < 50000 THEN 5
                    WHEN amt_usd < 1000000 THEN 6
                    ELSE 7
                END AS ord
            FROM '{clean_parquet}' GROUP BY 1, 5 ORDER BY 5
            """
        ).fetchall()
    ]
    splits = [
        {"split": r[0], "transactions": int(r[1]), "positives": int(r[2]), "rate": float(r[3])}
        for r in con.execute(
            f"""
            SELECT
                CASE
                    WHEN ts < TIMESTAMP '{val_start}' THEN 'train'
                    WHEN ts < TIMESTAMP '{test_normal_start}' THEN 'validation'
                    WHEN ts < TIMESTAMP '{test_tail_start}' THEN 'test_normal'
                    ELSE 'test_tail'
                END AS split_name,
                count(*), sum(label), avg(label),
                CASE
                    WHEN ts < TIMESTAMP '{val_start}' THEN 1
                    WHEN ts < TIMESTAMP '{test_normal_start}' THEN 2
                    WHEN ts < TIMESTAMP '{test_tail_start}' THEN 3
                    ELSE 4
                END AS ord
            FROM '{clean_parquet}' GROUP BY 1, 5 ORDER BY 5
            """
        ).fetchall()
    ]
    top_hubs = [
        {"account_key": r[0], "transactions": int(r[1]), "positives": int(r[2]), "rate": float(r[3]), "ach_count": int(r[4]), "volume_usd": float(r[5])}
        for r in con.execute(
            f"""
            SELECT a.account_key, count(*), sum(t.label), avg(t.label),
                   count(*) FILTER (WHERE t.pay_fmt = 'ACH'), sum(t.amt_usd)
            FROM '{clean_parquet}' t
            JOIN '{accounts_parquet}' a ON t.sender_id = a.account_id
            GROUP BY 1 ORDER BY 2 DESC LIMIT 15
            """
        ).fetchall()
    ]
    hourly = [
        {"hour": int(r[0]), "transactions": int(r[1]), "positives": int(r[2]), "rate": float(r[3])}
        for r in con.execute(
            f"""
            SELECT hour(ts), count(*), sum(label), avg(label)
            FROM '{clean_parquet}' GROUP BY 1 ORDER BY 1
            """
        ).fetchall()
    ]
    eda = {
        "dataset": "IBM AMLSim HI-Medium",
        "audit": audit_dict,
        "summary": summary,
        "splits": splits,
        "daily": daily,
        "by_format": by_format,
        "by_currency": by_currency,
        "amount_buckets": amount_buckets,
        "top_hubs": top_hubs,
        "hourly": hourly,
        "ingest_seconds": round(perf_counter() - started, 2),
    }
    eda_json.write_text(json.dumps(eda, indent=2), encoding="utf-8")
    con.close()
    print(f"Wrote {eda_json.name} in {perf_counter() - t6:.2f}s (total {perf_counter() - started:.2f}s)")
    return eda


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=RAW_CSV_PATH)
    parser.add_argument("--force", action="store_true", help="Re-parse raw CSV even if cached parquet exists.")
    args = parser.parse_args()
    ingest_dataset(csv_path=args.csv, force=args.force)


if __name__ == "__main__":
    main()
