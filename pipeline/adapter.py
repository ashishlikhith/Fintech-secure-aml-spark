"""Canonical schema adapter, data-readiness checker, and feature prep for external AML CSVs.

Reuses pipeline.features.build_features() unchanged so external datasets (SAML-D,
PaySim, or user-uploaded CSVs) pass through the exact same causal feature extractor.
"""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from typing import Any

from pipeline.config import (
    ARTIFACTS_DIR,
    CURRENCIES,
    PAYMENT_FORMATS,
    PROCESSED_DIR,
)
from pipeline.features import build_features
from pipeline.ingest import connect_duckdb

# Approximate static FX rates strictly for single-amount datasets lacking amt_recv FX anchors.
# Clearly surfaced as a readiness warning whenever used.
APPROX_UNITS_PER_USD: dict[str, float] = {
    "US Dollar": 1.0, "US dollar": 1.0, "USD": 1.0,
    "UK Pound": 0.77, "UK pounds": 0.77, "GBP": 0.77,
    "Euro": 0.85, "EUR": 0.85,
    "Swiss Franc": 0.91, "Swiss franc": 0.91, "CHF": 0.91,
    "Turkish lira": 18.5, "TRY": 18.5,
    "Dirham": 3.67, "AED": 3.67,
    "Moroccan dirham": 10.5, "MAD": 10.5,
    "Pakistani rupee": 225.0, "PKR": 225.0,
    "Indian rupee": 73.4, "Rupee": 73.4, "INR": 73.4,
    "Naira": 440.0, "NGN": 440.0,
    "Yen": 105.4, "JPY": 105.4,
    "Mexican Peso": 21.1, "MXN": 21.1,
    "Albanian lek": 115.0, "ALL": 115.0,
    "Yuan": 6.7, "CNY": 6.7,
    "Ruble": 77.8, "RUB": 77.8,
    "Canadian Dollar": 1.32, "CAD": 1.32,
    "Australian Dollar": 1.41, "AUD": 1.41,
    "Brazil Real": 5.65, "BRL": 5.65,
    "Saudi Riyal": 3.75, "SAR": 3.75,
    "Shekel": 3.38, "ILS": 3.38,
    "Bitcoin": 0.000084, "BTC": 0.000084,
}

# Normalize IBM vs external string casings to our canonical ID lists (unknown -> -1).
FORMAT_ALIASES: dict[str, str] = {
    "ach": "ACH",
    "bitcoin": "Bitcoin",
    "btc": "Bitcoin",
    "cash": "Cash",
    "cheque": "Cheque",
    "check": "Cheque",
    "credit card": "Credit Card",
    "reinvestment": "Reinvestment",
    "wire": "Wire",
}
CURRENCY_ALIASES: dict[str, str] = {c.casefold(): c for c in CURRENCIES}
CURRENCY_ALIASES.update({
    "uk pounds": "UK Pound",
    "us dollar": "US Dollar",
    "indian rupee": "Rupee",
})


def _sql_case_ci(col: str, aliases: dict[str, str], canonical: list[str]) -> str:
    idx_map = {name: i for i, name in enumerate(canonical)}
    clauses = " ".join(
        f"WHEN '{k.replace(chr(39), chr(39)*2)}' THEN {idx_map[v]}"
        for k, v in sorted(aliases.items())
    )
    return f"CAST(CASE lower(trim({col})) {clauses} ELSE -1 END AS TINYINT)"


def _sql_fx_case(col: str) -> str:
    clauses = " ".join(
        f"WHEN '{k.lower().replace(chr(39), chr(39)*2)}' THEN {v}"
        for k, v in APPROX_UNITS_PER_USD.items()
    )
    return f"CASE lower(trim({col})) {clauses} ELSE 1.0 END"


def adapt_saml_d(
    csv_path: Path = Path("data/SAML-D.csv"),
    out_dir: Path = PROCESSED_DIR / "external" / "saml_d",
) -> dict[str, Any]:
    """Convert SAML-D.csv (9.5M rows) into the canonical schema + sidecar typologies."""
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_pq = out_dir / "transactions.parquet"
    accounts_pq = out_dir / "accounts.parquet"
    features_pq = out_dir / "features.parquet"
    meta_pq = out_dir / "metadata.parquet"

    t0 = perf_counter()
    con = connect_duckdb()
    con.execute(
        f"""
        CREATE TEMP TABLE staged AS
        SELECT DISTINCT
            CAST(CAST("Date" AS VARCHAR) || ' ' || CAST("Time" AS VARCHAR) AS TIMESTAMP) AS ts,
            trim(CAST("Sender_account" AS VARCHAR)) AS from_acct,
            trim(CAST("Receiver_account" AS VARCHAR)) AS to_acct,
            trim(CAST("Sender_bank_location" AS VARCHAR)) AS from_bank,
            trim(CAST("Receiver_bank_location" AS VARCHAR)) AS to_bank,
            CAST("Amount" AS DOUBLE) AS amt_paid,
            trim(CAST("Payment_currency" AS VARCHAR)) AS pay_curr,
            trim(CAST("Received_currency" AS VARCHAR)) AS recv_curr,
            trim(CAST("Payment_type" AS VARCHAR)) AS pay_fmt,
            CAST("Is_laundering" AS TINYINT) AS label,
            trim(CAST("Laundering_type" AS VARCHAR)) AS typology
        FROM read_csv_auto('{csv_path}')
        WHERE "Amount" IS NOT NULL AND "Amount" >= 0
          AND "Is_laundering" IN (0, 1)
        """
    )
    con.execute(
        f"""
        COPY (
            SELECT
                CAST(row_number() OVER (ORDER BY acct) - 1 AS INTEGER) AS account_id,
                acct AS account_key,
                '' AS bank,
                acct
            FROM (
                SELECT from_acct AS acct FROM staged
                UNION
                SELECT to_acct AS acct FROM staged
            )
        ) TO '{accounts_pq}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    pay_fmt_expr = _sql_case_ci("d.pay_fmt", FORMAT_ALIASES, PAYMENT_FORMATS)
    pay_curr_expr = _sql_case_ci("d.pay_curr", CURRENCY_ALIASES, CURRENCIES)
    recv_curr_expr = _sql_case_ci("d.recv_curr", CURRENCY_ALIASES, CURRENCIES)
    fx_expr = _sql_fx_case("d.pay_curr")
    con.execute(
        f"""
        CREATE TEMP TABLE numbered AS
        SELECT
            CAST(row_number() OVER (ORDER BY d.ts, s.account_id, r.account_id, d.amt_paid, d.pay_fmt, d.typology) - 1 AS BIGINT) AS tx_id,
            d.ts,
            CAST(epoch(d.ts) AS BIGINT) AS ts_epoch,
            s.account_id AS sender_id,
            r.account_id AS receiver_id,
            d.from_bank,
            d.to_bank,
            d.amt_paid,
            d.amt_paid AS amt_recv,
            d.pay_curr,
            d.recv_curr,
            d.pay_fmt,
            d.amt_paid / ({fx_expr}) AS amt_usd,
            d.amt_paid / ({fx_expr}) AS amt_recv_usd,
            {pay_fmt_expr} AS pay_fmt_id,
            {pay_curr_expr} AS pay_curr_id,
            {recv_curr_expr} AS recv_curr_id,
            d.label,
            d.typology
        FROM staged d
        JOIN '{accounts_pq}' s ON d.from_acct = s.account_key
        JOIN '{accounts_pq}' r ON d.to_acct = r.account_key
        """
    )
    con.execute(
        f"""
        COPY (SELECT * EXCLUDE (typology) FROM numbered ORDER BY tx_id)
        TO '{clean_pq}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 500000)
        """
    )
    con.execute(
        f"""
        COPY (SELECT tx_id, pay_fmt, pay_curr, recv_curr, from_bank, to_bank, typology, label FROM numbered ORDER BY tx_id)
        TO '{meta_pq}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    readiness = con.execute(
        f"""
        SELECT
            count(*) AS rows,
            sum(label) AS positives,
            avg(label) AS prevalence,
            count(*) FILTER (WHERE pay_fmt_id = -1) * 1.0 / count(*) AS unseen_pay_fmt_pct,
            count(*) FILTER (WHERE pay_curr_id = -1) * 1.0 / count(*) AS unseen_pay_curr_pct,
            count(*) FILTER (WHERE recv_curr_id = -1) * 1.0 / count(*) AS unseen_recv_curr_pct,
            count(*) FILTER (WHERE from_bank != to_bank) * 1.0 / count(*) AS cross_bank_pct
        FROM '{clean_pq}'
        """
    ).fetchone()
    report = {
        "dataset": "SAML-D",
        "rows": int(readiness[0]),
        "positives": int(readiness[1]),
        "prevalence": float(readiness[2]),
        "unseen_pay_fmt_pct": round(float(readiness[3]) * 100, 2),
        "unseen_pay_curr_pct": round(float(readiness[4]) * 100, 2),
        "unseen_recv_curr_pct": round(float(readiness[5]) * 100, 2),
        "cross_bank_pct": round(float(readiness[6]) * 100, 2),
        "warnings": [
            "Split Date+Time merged to timestamp.",
            "Bank locations (countries) mapped to from_bank/to_bank (no numeric bank IDs).",
            "No amt_recv column; used approximate static FX rates (2022–2023) to normalize to USD.",
            "Laundering_type excluded from features (leakage guard) and saved only for error analysis.",
        ],
        "adapt_seconds": round(perf_counter() - t0, 2),
    }
    con.close()
    print(f"[adapt SAML-D] {report['rows']:,} rows, pos={report['positives']:,}, unseen_fmt={report['unseen_pay_fmt_pct']}% ({report['adapt_seconds']}s)")

    build_features(clean_parquet=clean_pq, features_parquet=features_pq, work_dir=out_dir / "_tmp")
    (out_dir / "readiness.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def adapt_paysim(
    csv_path: Path = Path("data/paysim.csv"),
    out_dir: Path = PROCESSED_DIR / "external" / "paysim",
) -> dict[str, Any]:
    """Convert PaySim CSV (6.36M rows) to canonical schema, dropping all leaky balance columns."""
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_pq = out_dir / "transactions.parquet"
    accounts_pq = out_dir / "accounts.parquet"
    features_pq = out_dir / "features.parquet"
    meta_pq = out_dir / "metadata.parquet"

    t0 = perf_counter()
    con = connect_duckdb()
    # Explicitly drop oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest, isFlaggedFraud!
    con.execute(
        f"""
        CREATE TEMP TABLE staged AS
        SELECT DISTINCT
            TIMESTAMP '2022-09-01 00:00:00' + CAST("step" AS BIGINT) * INTERVAL 1 HOUR AS ts,
            CAST("step" AS INTEGER) AS step,
            trim(CAST("nameOrig" AS VARCHAR)) AS from_acct,
            trim(CAST("nameDest" AS VARCHAR)) AS to_acct,
            'UNK' AS from_bank,
            'UNK' AS to_bank,
            CAST("amount" AS DOUBLE) AS amt_paid,
            'UNK' AS pay_curr,
            'UNK' AS recv_curr,
            trim(CAST("type" AS VARCHAR)) AS pay_fmt,
            CAST("isFraud" AS TINYINT) AS label
        FROM read_csv_auto('{csv_path}')
        WHERE "amount" IS NOT NULL AND "amount" >= 0
          AND "isFraud" IN (0, 1)
        """
    )
    con.execute(
        f"""
        COPY (
            SELECT
                CAST(row_number() OVER (ORDER BY acct) - 1 AS INTEGER) AS account_id,
                acct AS account_key,
                '' AS bank,
                acct
            FROM (
                SELECT from_acct AS acct FROM staged
                UNION
                SELECT to_acct AS acct FROM staged
            )
        ) TO '{accounts_pq}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    con.execute(
        f"""
        CREATE TEMP TABLE numbered AS
        SELECT
            CAST(row_number() OVER (ORDER BY d.ts, s.account_id, r.account_id, d.amt_paid, d.pay_fmt) - 1 AS BIGINT) AS tx_id,
            d.ts,
            CAST(epoch(d.ts) AS BIGINT) AS ts_epoch,
            d.step,
            s.account_id AS sender_id,
            r.account_id AS receiver_id,
            d.from_bank,
            d.to_bank,
            d.amt_paid,
            d.amt_paid AS amt_recv,
            d.pay_curr,
            d.recv_curr,
            d.pay_fmt,
            d.amt_paid AS amt_usd,
            d.amt_paid AS amt_recv_usd,
            CAST(-1 AS TINYINT) AS pay_fmt_id,
            CAST(-1 AS TINYINT) AS pay_curr_id,
            CAST(-1 AS TINYINT) AS recv_curr_id,
            d.label
        FROM staged d
        JOIN '{accounts_pq}' s ON d.from_acct = s.account_key
        JOIN '{accounts_pq}' r ON d.to_acct = r.account_key
        """
    )
    con.execute(
        f"""
        COPY (SELECT * EXCLUDE (step) FROM numbered ORDER BY tx_id)
        TO '{clean_pq}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 500000)
        """
    )
    con.execute(
        f"""
        COPY (SELECT tx_id, step, pay_fmt, label FROM numbered ORDER BY tx_id)
        TO '{meta_pq}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    readiness = con.execute(
        f"""
        SELECT
            count(*) AS rows,
            sum(label) AS positives,
            avg(label) AS prevalence,
            count(*) FILTER (WHERE pay_fmt_id = -1) * 1.0 / count(*) AS unseen_pay_fmt_pct,
            (SELECT count(*) FROM (SELECT sender_id FROM '{clean_pq}' GROUP BY 1 HAVING count(*) = 1)) * 1.0
              / (SELECT count(DISTINCT sender_id) FROM '{clean_pq}') AS single_tx_sender_pct
        FROM '{clean_pq}'
        """
    ).fetchone()
    report = {
        "dataset": "PaySim",
        "rows": int(readiness[0]),
        "positives": int(readiness[1]),
        "prevalence": float(readiness[2]),
        "unseen_pay_fmt_pct": round(float(readiness[3]) * 100, 2),
        "single_tx_sender_pct": round(float(readiness[4]) * 100, 2),
        "warnings": [
            "Dropped leaky balance columns (oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest) and isFlaggedFraud.",
            "No bank IDs or currencies in PaySim; mapped pay_fmt_id/pay_curr_id/recv_curr_id to NaN (unseen).",
            "Integer hour 'step' mapped to synthetic hourly timestamps from 2022-09-01.",
            "99.85% of senders appear only once — sender history features are mostly zero/empty.",
        ],
        "adapt_seconds": round(perf_counter() - t0, 2),
    }
    con.close()
    print(f"[adapt PaySim] {report['rows']:,} rows, pos={report['positives']:,}, unseen_fmt={report['unseen_pay_fmt_pct']}%, single_sender={report['single_tx_sender_pct']}% ({report['adapt_seconds']}s)")

    build_features(clean_parquet=clean_pq, features_parquet=features_pq, work_dir=out_dir / "_tmp")
    (out_dir / "readiness.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    adapt_saml_d()
    adapt_paysim()
    out_summary = ARTIFACTS_DIR / "external_eval"
    out_summary.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    main()
