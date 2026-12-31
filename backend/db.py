"""Database helpers for read-only DuckDB analytics and SQLite analyst state."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
PROCESSED_DIR = DATA_DIR / "processed"
DUCKDB_PATH = DATA_DIR / "aml.duckdb"
STATE_DB_PATH = DATA_DIR / "app_state.sqlite"
UPLOADS_DIR = DATA_DIR / "uploads"

VALID_DISPOSITIONS = {"new", "reviewing", "escalated", "sar_filed", "cleared"}

_sqlite_lock = threading.Lock()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


TEST_ALERTS_PARQUET = ARTIFACTS_DIR / "alerts" / "test_alerts.parquet"
EDA_OVERVIEW_JSON = ARTIFACTS_DIR / "metrics" / "eda_overview.json"


def has_full_duckdb() -> bool:
    return DUCKDB_PATH.is_file()


def get_duckdb() -> duckdb.DuckDBPyConnection:
    """Open a read-only connection to data/aml.duckdb, or an artifact-backed in-memory fallback."""
    if DUCKDB_PATH.is_file():
        return duckdb.connect(str(DUCKDB_PATH), read_only=True)

    con = duckdb.connect(":memory:")
    if TEST_ALERTS_PARQUET.is_file():
        pq_posix = TEST_ALERTS_PARQUET.resolve().as_posix().replace("'", "''")
        con.execute(f"CREATE VIEW test_alerts AS SELECT * FROM read_parquet('{pq_posix}')")
    else:
        con.execute(
            """
            CREATE TABLE test_alerts (
                tx_id BIGINT, ts TIMESTAMP, split VARCHAR, sender_key VARCHAR, receiver_key VARCHAR,
                from_bank VARCHAR, to_bank VARCHAR, amt_paid DOUBLE, amt_usd DOUBLE,
                pay_curr VARCHAR, recv_curr VARCHAR, pay_fmt VARCHAR, label TINYINT,
                raw_score FLOAT, calibrated_prob FLOAT, risk_band VARCHAR, top_reasons_json VARCHAR
            )
            """
        )

    if EDA_OVERVIEW_JSON.is_file():
        eda = json.loads(EDA_OVERVIEW_JSON.read_text(encoding="utf-8"))
        con.execute(
            "CREATE TABLE daily_stats (tx_date DATE, tx_count BIGINT, positives BIGINT, rate DOUBLE, volume_usd DOUBLE)"
        )
        for row in eda.get("daily") or []:
            con.execute(
                "INSERT INTO daily_stats VALUES (?, ?, ?, ?, ?)",
                [row["date"], int(row["transactions"]), int(row["positives"]), float(row["rate"]), float(row["volume_usd"])],
            )
        con.execute(
            "CREATE TABLE format_stats (pay_fmt VARCHAR, tx_count BIGINT, positives BIGINT, rate DOUBLE, self_transfers BIGINT, volume_usd DOUBLE)"
        )
        for row in eda.get("by_format") or []:
            con.execute(
                "INSERT INTO format_stats VALUES (?, ?, ?, ?, ?, ?)",
                [
                    row["payment_format"],
                    int(row["transactions"]),
                    int(row["positives"]),
                    float(row["rate"]),
                    int(row.get("self_transfers", 0)),
                    float(row["volume_usd"]),
                ],
            )
        con.execute(
            "CREATE TABLE currency_stats (pay_curr VARCHAR, tx_count BIGINT, positives BIGINT, rate DOUBLE, volume_usd DOUBLE)"
        )
        for row in eda.get("by_currency") or []:
            con.execute(
                "INSERT INTO currency_stats VALUES (?, ?, ?, ?, ?)",
                [row["currency"], int(row["transactions"]), int(row["positives"]), float(row["rate"]), float(row["volume_usd"])],
            )
        con.execute(
            "CREATE TABLE top_hubs (account_key VARCHAR, tx_count BIGINT, positives BIGINT, rate DOUBLE, ach_count BIGINT, volume_usd DOUBLE)"
        )
        for row in eda.get("top_hubs") or []:
            con.execute(
                "INSERT INTO top_hubs VALUES (?, ?, ?, ?, ?, ?)",
                [
                    row["account_key"],
                    int(row["transactions"]),
                    int(row["positives"]),
                    float(row["rate"]),
                    int(row.get("ach_count", 0)),
                    float(row["volume_usd"]),
                ],
            )
    return con


def init_sqlite() -> None:
    """Initialize SQLite tables for alert dispositions, case notes, and upload jobs."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    with _sqlite_lock:
        con = sqlite3.connect(STATE_DB_PATH)
        try:
            con.executescript(
                """
                PRAGMA journal_mode = WAL;
                CREATE TABLE IF NOT EXISTS case_dispositions (
                    tx_id INTEGER PRIMARY KEY,
                    status TEXT NOT NULL DEFAULT 'new',
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS case_notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tx_id INTEGER NOT NULL,
                    author TEXT NOT NULL DEFAULT 'Lead Analyst',
                    body TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_case_notes_tx ON case_notes(tx_id, id DESC);
                CREATE TABLE IF NOT EXISTS upload_jobs (
                    job_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    file_path TEXT NOT NULL,
                    status TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    progress_pct INTEGER NOT NULL DEFAULT 0,
                    top_pct REAL NOT NULL DEFAULT 0.5,
                    rows INTEGER,
                    col_map_json TEXT,
                    headers_json TEXT,
                    sample_rows_json TEXT,
                    profile_json TEXT,
                    routing_json TEXT,
                    metrics_json TEXT,
                    dropped_cols_json TEXT,
                    alerts_path TEXT,
                    anomaly_path TEXT,
                    alert_count INTEGER,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            con.commit()
        finally:
            con.close()


def get_sqlite() -> sqlite3.Connection:
    con = sqlite3.connect(STATE_DB_PATH, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con


def get_dispositions_map(tx_ids: list[int] | None = None) -> dict[int, dict[str, Any]]:
    con = get_sqlite()
    try:
        if tx_ids is not None and not tx_ids:
            return {}
        if tx_ids is not None:
            placeholders = ",".join("?" for _ in tx_ids)
            rows = con.execute(
                f"SELECT tx_id, status, updated_at FROM case_dispositions WHERE tx_id IN ({placeholders})",
                tx_ids,
            ).fetchall()
        else:
            rows = con.execute("SELECT tx_id, status, updated_at FROM case_dispositions").fetchall()
        return {
            int(r["tx_id"]): {"status": r["status"], "updated_at": r["updated_at"]}
            for r in rows
        }
    finally:
        con.close()


def get_note_counts(tx_ids: list[int]) -> dict[int, int]:
    if not tx_ids:
        return {}
    con = get_sqlite()
    try:
        placeholders = ",".join("?" for _ in tx_ids)
        rows = con.execute(
            f"SELECT tx_id, COUNT(*) AS cnt FROM case_notes WHERE tx_id IN ({placeholders}) GROUP BY tx_id",
            tx_ids,
        ).fetchall()
        return {int(r["tx_id"]): int(r["cnt"]) for r in rows}
    finally:
        con.close()


def set_disposition(tx_id: int, status: str) -> dict[str, Any]:
    if status not in VALID_DISPOSITIONS:
        raise ValueError(f"Invalid disposition '{status}'. Allowed: {sorted(VALID_DISPOSITIONS)}")
    now = utc_now_iso()
    with _sqlite_lock:
        con = get_sqlite()
        try:
            con.execute(
                """
                INSERT INTO case_dispositions (tx_id, status, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(tx_id) DO UPDATE SET status = excluded.status, updated_at = excluded.updated_at
                """,
                (tx_id, status, now),
            )
            con.commit()
        finally:
            con.close()
    return {"tx_id": tx_id, "status": status, "updated_at": now}


def get_notes(tx_id: int) -> list[dict[str, Any]]:
    con = get_sqlite()
    try:
        rows = con.execute(
            "SELECT id, tx_id, author, body, created_at FROM case_notes WHERE tx_id = ? ORDER BY id DESC",
            (tx_id,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        con.close()


def add_note(tx_id: int, body: str, author: str = "Lead Analyst") -> dict[str, Any]:
    clean_body = body.strip()
    if not clean_body:
        raise ValueError("Note body cannot be empty.")
    if len(clean_body) > 4000:
        raise ValueError("Note body exceeds 4000 characters.")
    clean_author = (author.strip() or "Lead Analyst")[:80]
    now = utc_now_iso()
    with _sqlite_lock:
        con = get_sqlite()
        try:
            cur = con.execute(
                "INSERT INTO case_notes (tx_id, author, body, created_at) VALUES (?, ?, ?, ?)",
                (tx_id, clean_author, clean_body, now),
            )
            con.commit()
            note_id = int(cur.lastrowid or 0)
        finally:
            con.close()
    return {"id": note_id, "tx_id": tx_id, "author": clean_author, "body": clean_body, "created_at": now}


def _strip_sql_comments_and_strings(sql: str) -> str:
    """Replace string literals and comments with spaces for safe keyword inspection."""
    out: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""
        if ch == "-" and nxt == "-":
            while i < n and sql[i] != "\n":
                i += 1
            out.append(" ")
        elif ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (sql[i] == "*" and sql[i + 1] == "/"):
                i += 1
            i += 2
            out.append(" ")
        elif ch == "'":
            i += 1
            while i < n:
                if sql[i] == "'" and i + 1 < n and sql[i + 1] == "'":
                    i += 2
                elif sql[i] == "'":
                    i += 1
                    break
                else:
                    i += 1
            out.append(" '' ")
        elif ch == '"':
            i += 1
            while i < n:
                if sql[i] == '"' and i + 1 < n and sql[i + 1] == '"':
                    i += 2
                elif sql[i] == '"':
                    i += 1
                    break
                else:
                    i += 1
            out.append(' "" ')
        else:
            out.append(ch)
            i += 1
    return "".join(out)


_ALLOWED_STARTS = {"SELECT", "WITH", "DESCRIBE", "SHOW", "EXPLAIN", "SUMMARIZE"}
_FORBIDDEN_KEYWORDS = {
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE", "REPLACE", "TRUNCATE",
    "COPY", "ATTACH", "DETACH", "EXPORT", "IMPORT", "PRAGMA", "SET", "RESET", "CALL",
    "LOAD", "INSTALL", "FORCE", "VACUUM", "CHECKPOINT", "BEGIN", "COMMIT", "ROLLBACK",
    "GRANT", "REVOKE", "USE",
}
_FORBIDDEN_FUNCTIONS = (
    "read_csv", "read_csv_auto", "read_parquet", "read_json", "read_json_auto",
    "read_ndjson", "read_text", "read_blob", "glob", "parquet_scan", "csv_scan",
    "http_get", "duckdb_secrets", "duckdb_settings",
)


def validate_readonly_sql(raw_sql: str) -> str:
    """Validate that a user query is a single read-only query against DuckDB catalog views."""
    sql = raw_sql.strip()
    if not sql:
        raise ValueError("Query cannot be empty.")
    if len(sql) > 10_000:
        raise ValueError("Query exceeds 10,000 characters.")

    stripped = _strip_sql_comments_and_strings(sql).strip()
    # Allow a single optional trailing semicolon.
    no_trailing = stripped[:-1].strip() if stripped.endswith(";") else stripped
    if ";" in no_trailing:
        raise ValueError("Only a single SQL statement is allowed.")

    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", no_trailing)
    if not tokens:
        raise ValueError("Query contains no valid SQL tokens.")

    first = tokens[0].upper()
    if first not in _ALLOWED_STARTS:
        raise ValueError(
            f"Only read-only queries ({', '.join(sorted(_ALLOWED_STARTS))}) are allowed; got '{first}'."
        )

    upper_tokens = {t.upper() for t in tokens}
    blocked = upper_tokens & _FORBIDDEN_KEYWORDS
    if blocked:
        raise ValueError(f"Blocked SQL keyword(s) in read-only explorer: {', '.join(sorted(blocked))}.")

    low = no_trailing.lower()
    for fn in _FORBIDDEN_FUNCTIONS:
        if re.search(rf"\b{re.escape(fn)}\b", low):
            raise ValueError(f"Direct file/network reader '{fn}' is disabled in the SQL explorer.")

    return sql[:-1].strip() if sql.endswith(";") else sql


def update_upload_job(job_id: str, **fields: Any) -> None:
    if not fields:
        return
    fields["updated_at"] = utc_now_iso()
    sets = ", ".join(f"{k} = ?" for k in fields)
    vals = []
    for v in fields.values():
        if isinstance(v, (dict, list)):
            vals.append(json.dumps(v))
        else:
            vals.append(v)
    vals.append(job_id)
    with _sqlite_lock:
        con = get_sqlite()
        try:
            con.execute(f"UPDATE upload_jobs SET {sets} WHERE job_id = ?", vals)
            con.commit()
        finally:
            con.close()


def get_upload_job(job_id: str) -> dict[str, Any] | None:
    con = get_sqlite()
    try:
        row = con.execute("SELECT * FROM upload_jobs WHERE job_id = ?", (job_id,)).fetchone()
        return _deserialize_job(dict(row)) if row else None
    finally:
        con.close()


def list_upload_jobs() -> list[dict[str, Any]]:
    con = get_sqlite()
    try:
        rows = con.execute("SELECT * FROM upload_jobs ORDER BY created_at DESC LIMIT 50").fetchall()
        return [_deserialize_job(dict(r)) for r in rows]
    finally:
        con.close()


def _deserialize_job(row: dict[str, Any]) -> dict[str, Any]:
    for col in ("col_map", "headers", "sample_rows", "profile", "routing", "metrics", "dropped_cols"):
        raw = row.pop(f"{col}_json", None)
        row[col] = json.loads(raw) if raw else None
    return row
