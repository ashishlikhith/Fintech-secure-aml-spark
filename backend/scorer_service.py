"""Streaming CSV inspection, smart column mapping, and async routed AML scoring."""

from __future__ import annotations

import csv
import gc
import json
import re
import threading
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from backend.db import PROCESSED_DIR, REPO_ROOT, get_upload_job, update_upload_job
from pipeline.anomaly import fit_score_unsupervised_ensemble
from pipeline.config import CATEGORICAL_FEATURES, MODEL_REGISTRY_JSON
from pipeline.ingest import connect_duckdb
from pipeline.router import inspect_dataset, load_v2_matrix, rank_budget_alerts, select_strategy
from pipeline.score_external import _eval_scores, adapt_generic_csv

CAT_SET = set(CATEGORICAL_FEATURES)
MAX_UPLOAD_BYTES = 3 * 1024 * 1024 * 1024  # 3 GiB hard limit

_FIELD_CANDIDATES: dict[str, list[str]] = {
    "ts": ["timestamp", "ts", "datetime", "trans_date_trans_time", "transaction_time", "created_at"],
    "date": ["date", "tx_date", "trans_date"],
    "time": ["time", "tx_time", "trans_time"],
    "step_hours": ["step"],
    "from_acct": [
        "sender_account", "nameorig", "from_account", "account", "sender_id",
        "customer", "cc_num", "source_account", "origin_account",
    ],
    "to_acct": [
        "receiver_account", "namedest", "to_account", "account.1", "receiver_id",
        "merchant", "dest_account", "target_account", "beneficiary",
    ],
    "from_bank": ["from bank", "sender_bank_location", "from_bank", "origin_bank", "sender_bank"],
    "to_bank": ["to bank", "receiver_bank_location", "to_bank", "dest_bank", "receiver_bank"],
    "amt_paid": ["amount paid", "amount", "amt", "amt_paid", "tx_amount", "transaction_amount"],
    "amt_recv": ["amount received", "amt_recv", "received_amount"],
    "pay_curr": ["payment currency", "payment_currency", "currency", "pay_curr"],
    "recv_curr": ["receiving currency", "received_currency", "recv_curr"],
    "pay_fmt": ["payment format", "payment_type", "type", "category", "pay_fmt", "channel", "method"],
    "label": ["is laundering", "is_laundering", "isfraud", "is_fraud", "fraud", "label", "target"],
}


def sanitize_filename(name: str) -> str:
    base = Path(name or "upload.csv").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return cleaned[:100] or "upload.csv"


def sniff_csv(csv_path: Path, sample_limit: int = 25) -> tuple[list[str], list[list[str]], dict[str, str]]:
    """Read header and first sample rows cheaply without loading large CSVs into memory."""
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        sample_bytes = f.read(16384)
        f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample_bytes, delimiters=",;\t|")
            delimiter = dialect.delimiter
        except csv.Error:
            delimiter = ","
        reader = csv.reader(f, delimiter=delimiter)
        raw_headers = next(reader, [])
        # Deduplicate duplicate headers like IBM's two 'Account' columns.
        seen: dict[str, int] = {}
        headers: list[str] = []
        for h in raw_headers:
            h_clean = h.strip()
            count = seen.get(h_clean, 0)
            seen[h_clean] = count + 1
            headers.append(h_clean if count == 0 else f"{h_clean}.{count}")
        samples: list[list[str]] = []
        for _ in range(sample_limit):
            row = next(reader, None)
            if row is None:
                break
            samples.append(row[: len(headers)])
    return headers, samples, suggest_column_map(headers)


def compute_csv_validation(headers: list[str], sample_rows: list[list[str]], suggested_map: dict[str, str]) -> dict[str, Any]:
    """Summarize real sample-level data quality for the guided CSV upload wizard."""
    n = len(sample_rows)
    missing_by_col: dict[str, int] = {}
    for ci, h in enumerate(headers):
        miss = sum(1 for r in sample_rows if ci >= len(r) or str(r[ci]).strip() == "")
        if miss > 0:
            missing_by_col[h] = miss
    duplicates = [h for h in headers if "." in h and h.rsplit(".", 1)[0] in headers]
    warnings: list[str] = []
    if duplicates:
        warnings.append(f"Duplicate header(s) automatically renamed: {', '.join(duplicates)}")
    if missing_by_col:
        top = ", ".join(f"{k} ({v}/{n})" for k, v in list(missing_by_col.items())[:4])
        warnings.append(f"Blank values found in sample rows: {top}")
    if "label" not in suggested_map:
        warnings.append("No fraud/laundering label column detected — Meridian will run in unlabeled rank-budget scoring mode.")
    required_ok = all(suggested_map.get(k) for k in ("from_acct", "to_acct", "amt_paid")) and bool(
        suggested_map.get("ts")
        or (suggested_map.get("date") and suggested_map.get("time"))
        or suggested_map.get("step_hours")
        or suggested_map.get("step_seconds")
    )
    return {
        "sample_row_count": n,
        "column_count": len(headers),
        "duplicate_headers_renamed": duplicates,
        "missing_by_col": missing_by_col,
        "required_auto_matched": required_ok,
        "has_detected_label": bool(suggested_map.get("label")),
        "warnings": warnings,
    }


def suggest_column_map(headers: list[str]) -> dict[str, str]:
    """Infer canonical column mapping from uploaded CSV header names."""
    norm = {h.strip().lower(): h for h in headers}
    mapping: dict[str, str] = {}

    for field, candidates in _FIELD_CANDIDATES.items():
        if field == "date" and "ts" in mapping:
            continue
        if field == "time" and "ts" in mapping:
            continue
        if field == "step_hours" and ("ts" in mapping or ("date" in mapping and "time" in mapping)):
            continue
        for cand in candidates:
            if cand in norm:
                # Don't map both from_acct and to_acct to the exact same header.
                if field == "to_acct" and norm[cand] == mapping.get("from_acct"):
                    continue
                mapping[field] = norm[cand]
                break

    # Substring fallback for non-standard headers.
    if "from_acct" not in mapping:
        for h in headers:
            hl = h.lower()
            if any(k in hl for k in ("sender", "orig", "from_acc", "source", "customer")):
                mapping["from_acct"] = h
                break
    if "to_acct" not in mapping:
        for h in headers:
            hl = h.lower()
            if h == mapping.get("from_acct"):
                continue
            if any(k in hl for k in ("receiv", "dest", "to_acc", "merchant", "benefic", "target")):
                mapping["to_acct"] = h
                break
    if "amt_paid" not in mapping:
        for h in headers:
            if "amount" in h.lower() or "amt" in h.lower() or "value" in h.lower():
                mapping["amt_paid"] = h
                break
    return mapping


def _resolve_model_path(raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (REPO_ROOT / p)


def _run_scoring_job(job_id: str, csv_path: Path, col_map: dict[str, Any], top_pct: float) -> None:
    work_dir = PROCESSED_DIR / "uploads" / job_id
    try:
        update_upload_job(job_id, status="running", stage="adapting_csv", progress_pct=12)
        info = adapt_generic_csv(csv_path, work_dir, col_map)
        n_rows = int(info["rows"])
        if n_rows < 10:
            raise ValueError(f"Only {n_rows} valid rows remained after cleaning. Check your column mapping.")

        update_upload_job(job_id, status="running", stage="inspecting_drift", progress_pct=42, rows=n_rows)
        clean_pq = work_dir / "transactions.parquet"
        feat_pq = work_dir / "features.parquet"
        extra_pq = work_dir / "extra_features.parquet"
        profile = inspect_dataset(
            clean_pq,
            feat_pq,
            extra_pq,
            dataset_name=csv_path.name,
            has_bank_ids=info["has_bank_ids"],
            has_currencies=info["has_currencies"],
        )
        routing = select_strategy(profile)

        update_upload_job(
            job_id,
            status="running",
            stage="scoring_models",
            progress_pct=65,
            profile=profile,
            routing=routing,
        )

        registry = json.loads(MODEL_REGISTRY_JSON.read_text(encoding="utf-8"))
        full_cols = registry["feature_sets"]["full_v2"]
        uni_cols = registry["feature_sets"]["universal_v2"]
        inv_cols = registry["feature_sets"]["invariant_v2"]

        def _score_xgb(key: str, cols: list[str], X: np.ndarray) -> np.ndarray:
            meta = registry["models"][key]
            booster = xgb.Booster()
            booster.load_model(str(_resolve_model_path(meta["path"])))
            ft = ["c" if c in CAT_SET else "q" for c in cols]
            dm = xgb.DMatrix(X, feature_names=cols, feature_types=ft, enable_categorical=("c" in ft))
            return booster.predict(dm, iteration_range=(0, int(meta["best_iteration"]))).astype(np.float32)

        where_sql = "1=1"
        if profile["has_labels"]:
            con = connect_duckdb()
            cut = con.execute(f"SELECT quantile_disc(ts, 0.80) FROM '{clean_pq}'").fetchone()[0]
            con.close()
            where_sql = f"f.ts >= TIMESTAMP '{cut}'"

        tx_ids, X_uni, y = load_v2_matrix(feat_pq, extra_pq, uni_cols, where_sql)
        uni_scores = _score_xgb("universal_hi_v2", uni_cols, X_uni)
        ano = fit_score_unsupervised_ensemble(X_uni, uni_cols)
        del X_uni
        gc.collect()

        _, X_inv, _ = load_v2_matrix(feat_pq, extra_pq, inv_cols, where_sql)
        inv_scores = _score_xgb("universal_hi_invariant", inv_cols, X_inv)
        del X_inv
        gc.collect()

        _, X_full, _ = load_v2_matrix(feat_pq, extra_pq, full_cols, where_sql, CAT_SET)
        if not info["has_bank_ids"] and "is_cross_bank" in full_cols:
            X_full[:, full_cols.index("is_cross_bank")] = np.nan
        if not info["has_currencies"] and "is_cross_currency" in full_cols:
            X_full[:, full_cols.index("is_cross_currency")] = np.nan
        full_scores = _score_xgb("hi_full_v2", full_cols, X_full)
        del X_full
        gc.collect()

        if routing["route"] == "full_hi_with_specialists":
            chosen = full_scores
        elif routing["route"] == "universal_invariant_transfer":
            chosen = inv_scores
        else:
            chosen = ano["scores"]

        update_upload_job(job_id, status="running", stage="writing_alerts", progress_pct=88)

        alert_mask = rank_budget_alerts(chosen, top_pct=top_pct)
        alerts_out = work_dir / "routed_alerts.parquet"
        anomaly_out = work_dir / "anomaly_lane_alerts.parquet"
        con = connect_duckdb()
        df_a = pd.DataFrame({"tx_id": tx_ids[alert_mask], "risk_score": chosen[alert_mask]})
        con.register("a_tmp", df_a)
        con.execute(
            f"""
            COPY (
                SELECT a.tx_id, t.ts, t.from_bank, t.to_bank, t.amt_paid, t.amt_usd,
                       t.pay_curr, t.pay_fmt, t.label, a.risk_score
                FROM a_tmp a JOIN '{clean_pq}' t ON a.tx_id = t.tx_id
                ORDER BY a.risk_score DESC
            ) TO '{alerts_out}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        ano_mask = rank_budget_alerts(ano["scores"], top_pct=min(top_pct, 0.5))
        df_an = pd.DataFrame({"tx_id": tx_ids[ano_mask], "anomaly_score": ano["scores"][ano_mask]})
        con.register("an_tmp", df_an)
        con.execute(
            f"""
            COPY (
                SELECT a.tx_id, t.ts, t.from_bank, t.to_bank, t.amt_paid, t.amt_usd,
                       t.pay_curr, t.pay_fmt, t.label, a.anomaly_score
                FROM an_tmp a JOIN '{clean_pq}' t ON a.tx_id = t.tx_id
                ORDER BY a.anomaly_score DESC
            ) TO '{anomaly_out}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        con.close()

        metrics: dict[str, Any] | None = None
        if profile["has_labels"] and y.sum() > 0:
            metrics = {
                "routed_chosen": _eval_scores(y, chosen),
                "hi_full_v2_53f": _eval_scores(y, full_scores, thr=registry["models"]["hi_full_v2"]["val_threshold"]),
                "universal_hi_v2_47f": _eval_scores(y, uni_scores),
                "invariant_hi_v2_40f": _eval_scores(y, inv_scores),
                "unsupervised_ensemble": _eval_scores(y, ano["scores"]),
            }

        update_upload_job(
            job_id,
            status="completed",
            stage="completed",
            progress_pct=100,
            metrics=metrics,
            dropped_cols=ano["dropped_constant_features"],
            alerts_path=str(alerts_out),
            anomaly_path=str(anomaly_out),
            alert_count=int(alert_mask.sum()),
            error=None,
        )
    except Exception as exc:
        update_upload_job(
            job_id,
            status="failed",
            stage="failed",
            progress_pct=100,
            error=f"{type(exc).__name__}: {exc}",
        )
        traceback.print_exc()


def launch_scoring_job(job_id: str, col_map: dict[str, Any], top_pct: float) -> dict[str, Any]:
    job = get_upload_job(job_id)
    if not job:
        raise FileNotFoundError(f"Upload job '{job_id}' not found.")
    csv_path = Path(job["file_path"])
    if not csv_path.is_file():
        raise FileNotFoundError("Uploaded CSV file is missing on disk.")
    if not col_map.get("from_acct") or not col_map.get("to_acct") or not col_map.get("amt_paid"):
        raise ValueError("Column mapping requires at least 'from_acct', 'to_acct', and 'amt_paid'.")
    if not (col_map.get("ts") or (col_map.get("date") and col_map.get("time")) or col_map.get("step_hours") or col_map.get("step_seconds")):
        raise ValueError("Column mapping requires a timestamp ('ts', 'date'+'time', 'step_hours', or 'step_seconds').")

    clamped_pct = max(0.05, min(float(top_pct), 10.0))
    update_upload_job(job_id, status="queued", stage="queued", progress_pct=5, col_map=col_map, top_pct=clamped_pct, error=None)
    t = threading.Thread(target=_run_scoring_job, args=(job_id, csv_path, col_map, clamped_pct), daemon=True)
    t.start()
    return get_upload_job(job_id) or job
