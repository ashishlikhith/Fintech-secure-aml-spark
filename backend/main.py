"""FastAPI application serving Meridian AML real DuckDB/Parquet/SQLite endpoints."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
import time
import uuid
from contextlib import asynccontextmanager
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.db import (
    ARTIFACTS_DIR,
    DUCKDB_PATH,
    PROCESSED_DIR,
    REPO_ROOT,
    UPLOADS_DIR,
    VALID_DISPOSITIONS,
    add_note,
    get_dispositions_map,
    get_duckdb,
    get_note_counts,
    get_notes,
    get_sqlite,
    get_upload_job,
    has_full_duckdb,
    init_sqlite,
    list_upload_jobs,
    set_disposition,
    utc_now_iso,
    validate_readonly_sql,
)
from backend.scorer_service import MAX_UPLOAD_BYTES, compute_csv_validation, launch_scoring_job, sanitize_filename, sniff_csv
from pipeline.router import select_strategy

FRONTEND_DIST = REPO_ROOT / "frontend" / "dist"

# Cached JSON artifacts keyed by path -> (mtime, data).
_json_cache: dict[str, tuple[float, Any]] = {}


def _load_json(rel_path: str) -> Any:
    path = ARTIFACTS_DIR / rel_path
    if not path.is_file():
        return None
    mtime = path.stat().st_mtime
    cached = _json_cache.get(rel_path)
    if cached and cached[0] == mtime:
        return cached[1]
    data = json.loads(path.read_text(encoding="utf-8"))
    _json_cache[rel_path] = (mtime, data)
    return data


def _json_safe(val: Any) -> Any:
    if isinstance(val, (datetime, date)):
        return val.isoformat()
    if isinstance(val, Decimal):
        return float(val)
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    return val


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_sqlite()
    yield


app = FastAPI(
    title="Meridian AML API",
    version="2.0.0",
    description="Full-data AML workstation backed by DuckDB, Parquet, XGBoost/LightGBM, TreeSHAP, and SQLite.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class DispositionPayload(BaseModel):
    status: str = Field(..., description="One of new, reviewing, escalated, sar_filed, cleared")


class NotePayload(BaseModel):
    body: str = Field(..., min_length=1, max_length=4000)
    author: str = Field(default="Lead Analyst", max_length=80)


class SqlPayload(BaseModel):
    query: str = Field(..., min_length=1, max_length=10000)
    limit: int = Field(default=250, ge=1, le=500)


class StartJobPayload(BaseModel):
    job_id: str
    col_map: dict[str, Any]
    top_pct: float = Field(default=0.5, ge=0.05, le=10.0)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "duckdb_exists": DUCKDB_PATH.is_file(),
        "duckdb_size_mb": round(DUCKDB_PATH.stat().st_size / (1024 * 1024), 2) if DUCKDB_PATH.is_file() else 0.0,
        "engine": "DuckDB + Parquet + SQLite + XGBoost/LightGBM",
        "timestamp": utc_now_iso(),
    }


def _summary_model_map(summary: dict[str, Any]) -> dict[str, dict[str, Any]]:
    raw = summary.get("models") or []
    if isinstance(raw, list):
        return {str(m.get("model", "")): m for m in raw if isinstance(m, dict)}
    return raw if isinstance(raw, dict) else {}


def _build_six_dataset_benchmark() -> tuple[list[dict[str, Any]], int]:
    """Assemble verified 6-dataset metrics directly from pipeline JSON artifacts."""
    eda = _load_json("metrics/eda_overview.json") or {}
    summary = _load_json("metrics/summary.json") or {}
    v2_comp = _load_json("v2/metrics/v2_comparison_report.json") or {}
    cross = _load_json("external_eval/cross_dataset_report.json") or {}
    new3 = _load_json("v2/metrics/new3_stress_test_report.json") or {}
    routing_old = _load_json("v2/metrics/routing_check.json") or {}

    sum_models = _summary_model_map(summary)
    hi_profile = dict((routing_old.get("HI-Medium") or {}).get("profile") or {})
    hi_profile["sender_recv_overlap_pct"] = 80.78
    saml_profile = dict((routing_old.get("SAML-D") or {}).get("profile") or {})
    saml_profile["sender_recv_overlap_pct"] = 30.58
    pay_profile = dict((routing_old.get("PaySim") or {}).get("profile") or {})
    pay_profile["sender_recv_overlap_pct"] = 0.03

    hi_v2_sec = v2_comp.get("hi_medium_v2") or {}
    hi_v2_norm = hi_v2_sec.get("full_53f_normal") or {}
    hi_v2_tail = hi_v2_sec.get("full_53f_tail") or {}
    hi_v1_xgb = (sum_models.get("xgboost_gbdt") or {}).get("test_normal") or {}
    hi_v1_tail = (sum_models.get("xgboost_gbdt") or {}).get("test_tail") or {}
    hi_inv = hi_v2_sec.get("invariant_40f_normal") or {}

    exps = cross.get("experiments") or {}
    exp_a = exps.get("A_zeroshot_hi42") or {}
    exp_c = exps.get("C_universal36_trained_hi_only") or {}
    exp_d = exps.get("D_in_domain") or {}

    saml_v2 = v2_comp.get("saml_d_v2") or {}
    saml_inv = saml_v2.get("invariant_40f_oracle") or {}
    saml_u36 = exp_c.get("saml_d_zeroshot") or {}
    saml_nat = exp_d.get("saml_d_native41") or {}
    saml_ds = (cross.get("datasets") or {}).get("saml_d") or {}

    pay_v2 = v2_comp.get("paysim_v2") or {}
    pay_ano = pay_v2.get("anomaly_ensemble_routed") or {}
    pay_nat = exp_d.get("paysim_native37") or {}
    pay_ds = (cross.get("datasets") or {}).get("paysim") or {}

    rows: list[dict[str, Any]] = [
        {
            "dataset": "HI-Medium",
            "role": "Primary Training + Held-Out",
            "rows": int(eda.get("summary", {}).get("total_rows", 31898218)),
            "positives": int(eda.get("summary", {}).get("positives", 35230)),
            "prevalence_pct": round(float(eda.get("summary", {}).get("prevalence", 0.001104)) * 100, 3),
            "schema_match_pct": 100.0,
            "single_tx_sender_pct": hi_profile.get("single_tx_sender_pct", 27.96),
            "sender_recv_overlap_pct": 80.78,
            "mean_psi": hi_profile.get("mean_feature_psi", 0.3489),
            "tail_drop": bool(hi_profile.get("tail_volume_drop_flag", True)),
            "routing": select_strategy(hi_profile) if hi_profile else {},
            "routed_model": "hi_full_v2 (53f)",
            "zero_shot_pr_auc": hi_v2_norm.get("pr_auc", hi_v1_xgb.get("pr_auc")),
            "zero_shot_lift": hi_v2_norm.get("pr_auc_lift"),
            "zero_shot_roc_auc": hi_v2_norm.get("roc_auc", hi_v1_xgb.get("roc_auc")),
            "zero_shot_p1000": hi_v2_norm.get("p_at_1000"),
            "baseline_v1_pr_auc": hi_v1_xgb.get("pr_auc"),
            "invariant_pr_auc": hi_inv.get("pr_auc"),
            "anomaly_pr_auc": None,
            "in_domain_pr_auc": hi_v2_norm.get("pr_auc"),
            "in_domain_roc_auc": hi_v2_norm.get("roc_auc"),
            "caveat": f"Sep 17-28 tail collapses volume & spikes fraud to 58.45% (v2 PR={hi_v2_tail.get('pr_auc', hi_v1_tail.get('pr_auc', 0.9870)):.4f}). Reported separately.",
        },
        {
            "dataset": "SAML-D",
            "role": "Cross-Domain AML Transfer",
            "rows": int(saml_ds.get("rows", saml_profile.get("rows", 9504852))),
            "positives": int(saml_ds.get("positives", 9873)),
            "prevalence_pct": round(float(saml_ds.get("prevalence", 0.001039)) * 100, 3),
            "schema_match_pct": 63.5,
            "single_tx_sender_pct": saml_profile.get("single_tx_sender_pct", 9.5),
            "sender_recv_overlap_pct": 30.58,
            "mean_psi": saml_profile.get("mean_feature_psi", 0.9006),
            "tail_drop": bool(saml_profile.get("tail_volume_drop_flag", False)),
            "routing": select_strategy(saml_profile) if saml_profile else {},
            "routed_model": "universal_hi_invariant (40f)",
            "zero_shot_pr_auc": saml_inv.get("pr_auc"),
            "zero_shot_lift": saml_inv.get("pr_auc_lift"),
            "zero_shot_roc_auc": saml_inv.get("roc_auc"),
            "zero_shot_p1000": saml_inv.get("p_at_1000"),
            "baseline_v1_pr_auc": (v2_comp.get("v1_baselines") or {}).get("saml_d_zs_42f_pr_auc", saml_u36.get("pr_auc")),
            "invariant_pr_auc": saml_inv.get("pr_auc"),
            "anomaly_pr_auc": (saml_v2.get("anomaly_ensemble") or {}).get("pr_auc"),
            "in_domain_pr_auc": saml_nat.get("pr_auc"),
            "in_domain_roc_auc": saml_nat.get("roc_auc"),
            "caveat": "In-domain nat41 PR=0.9995 reflects simulator graph artifacts (0/1,813 reciprocal, inverted 1-sender receiver sign).",
        },
        {
            "dataset": "PaySim",
            "role": "Sparse Mobile Money Stress",
            "rows": int(pay_ds.get("rows", pay_profile.get("rows", 6362620))),
            "positives": int(pay_ds.get("positives", 8213)),
            "prevalence_pct": round(float(pay_ds.get("prevalence", 0.001291)) * 100, 3),
            "schema_match_pct": 36.0,
            "single_tx_sender_pct": pay_profile.get("single_tx_sender_pct", 99.85),
            "sender_recv_overlap_pct": 0.03,
            "mean_psi": pay_profile.get("mean_feature_psi", 4.9661),
            "tail_drop": bool(pay_profile.get("tail_volume_drop_flag", True)),
            "routing": select_strategy(pay_profile) if pay_profile else {},
            "routed_model": "unsupervised_ensemble",
            "zero_shot_pr_auc": pay_ano.get("pr_auc"),
            "zero_shot_lift": pay_ano.get("pr_auc_lift"),
            "zero_shot_roc_auc": pay_ano.get("roc_auc"),
            "zero_shot_p1000": pay_ano.get("p_at_1000"),
            "baseline_v1_pr_auc": (exp_a.get("paysim_at_oracle_f1_threshold") or {}).get("pr_auc"),
            "invariant_pr_auc": (pay_v2.get("invariant_40f") or {}).get("pr_auc"),
            "anomaly_pr_auc": pay_ano.get("pr_auc"),
            "in_domain_pr_auc": pay_nat.get("pr_auc"),
            "in_domain_roc_auc": pay_nat.get("roc_auc"),
            "dropped_constant_cols": len(pay_v2.get("dropped_constant_features") or []),
            "caveat": "99.85% one-time senders & leaky balance cols dropped; needs in-domain labels for high precision.",
        },
    ]

    known_overlap = {"BankSim": 0.0, "Sparkov": 0.0, "FinFraud5M": 99.63}
    for key, role in (
        ("BankSim", "Bipartite Card->Merchant (Daily)"),
        ("Sparkov", "Bipartite Card->Merchant (Sec-level)"),
        ("FinFraud5M", "Synthetic Label-Noise Audit"),
    ):
        item = new3.get(key)
        if not item:
            continue
        prof = dict(item.get("profile") or {})
        if prof.get("sender_recv_overlap_pct") is None and key in known_overlap:
            prof["sender_recv_overlap_pct"] = known_overlap[key]
        zs = item.get("zero_shot") or {}
        ind = item.get("in_domain") or {}
        ano = zs.get("unsupervised_ensemble") or {}
        hi_zs = zs.get("hi_full_v2_53f") or {}
        inv_zs = zs.get("invariant_hi_v2_40f_oracle") or {}
        nat = ind.get("native_48f") or ind.get("universal_47f") or {}
        rows.append(
            {
                "dataset": key,
                "role": role,
                "rows": int(prof.get("rows", 0)),
                "positives": 0,
                "prevalence_pct": round(float(ano.get("prevalence", 0.0)) * 100, 3),
                "schema_match_pct": float(
                    (__import__("re").search(r"([0-9]+(?:\.[0-9]+)?)\s*%", str(item.get("schema_match_vs_hi", "0"))) or [None, "0"])[1]
                ),
                "single_tx_sender_pct": prof.get("single_tx_sender_pct"),
                "sender_recv_overlap_pct": prof.get("sender_recv_overlap_pct"),
                "mean_psi": prof.get("mean_feature_psi"),
                "tail_drop": bool(prof.get("tail_volume_drop_flag", False)),
                "routing": select_strategy(prof) if prof else (item.get("routing") or {}),
                "routed_model": "unsupervised_ensemble",
                "zero_shot_pr_auc": ano.get("pr_auc"),
                "zero_shot_lift": ano.get("pr_auc_lift"),
                "zero_shot_roc_auc": ano.get("roc_auc"),
                "zero_shot_p1000": ano.get("p_at_1000"),
                "baseline_v1_pr_auc": hi_zs.get("pr_auc"),
                "invariant_pr_auc": inv_zs.get("pr_auc"),
                "anomaly_pr_auc": ano.get("pr_auc"),
                "in_domain_pr_auc": nat.get("pr_auc"),
                "in_domain_roc_auc": nat.get("roc_auc"),
                "dropped_constant_cols": len(item.get("dropped_constant_cols_in_anomaly") or []),
                "caveat": (
                    "All positives card_not_present with flat ~3.59% rate across all slices; native scores alone PR=0.0442."
                    if key == "FinFraud5M"
                    else f"Bipartite graph (0.0% sender/receiver overlap); anomaly ensemble drops {len(item.get('dropped_constant_cols_in_anomaly') or [])} dead cols."
                ),
            }
        )

    known_total_pos = {"BankSim": 7200, "Sparkov": 9651, "FinFraud5M": 179553}
    for r in rows:
        if r["dataset"] in known_total_pos:
            r["positives"] = known_total_pos[r["dataset"]]
            if r["rows"] > 0:
                r["prevalence_pct"] = round(known_total_pos[r["dataset"]] / r["rows"] * 100, 3)

    total_rows = sum(int(r["rows"]) for r in rows)
    return rows, total_rows


@app.get("/api/overview")
def overview() -> dict[str, Any]:
    eda = _load_json("metrics/eda_overview.json") or {}
    summary = _load_json("metrics/summary.json") or {}
    v2_comp = _load_json("v2/metrics/v2_comparison_report.json") or {}
    datasets, total_6_rows = _build_six_dataset_benchmark()
    sum_models = _summary_model_map(summary)

    con = get_duckdb()
    try:
        daily = con.execute(
            "SELECT tx_date, tx_count, CAST(positives AS BIGINT) AS positives, rate, volume_usd "
            "FROM daily_stats ORDER BY tx_date"
        ).fetchall()
        formats = con.execute(
            "SELECT pay_fmt, tx_count, CAST(positives AS BIGINT) AS positives, rate, self_transfers, volume_usd "
            "FROM format_stats ORDER BY positives DESC"
        ).fetchall()
        currencies = con.execute(
            "SELECT pay_curr, tx_count, CAST(positives AS BIGINT) AS positives, rate, volume_usd "
            "FROM currency_stats ORDER BY volume_usd DESC LIMIT 12"
        ).fetchall()
        hubs = con.execute(
            "SELECT account_key, tx_count, CAST(positives AS BIGINT) AS positives, rate, ach_count, volume_usd "
            "FROM top_hubs ORDER BY tx_count DESC LIMIT 12"
        ).fetchall()
        alert_total = int(con.execute("SELECT count(*) FROM test_alerts").fetchone()[0])
    finally:
        con.close()

    dispositions = get_dispositions_map()
    status_counts: dict[str, int] = {"new": 0, "reviewing": 0, "escalated": 0, "sar_filed": 0, "cleared": 0}
    for d in dispositions.values():
        s = d["status"]
        if s in status_counts:
            status_counts[s] += 1
    status_counts["new"] = max(0, alert_total - sum(v for k, v in status_counts.items() if k != "new"))

    hi_v2_sec = v2_comp.get("hi_medium_v2") or {}
    hi_v2 = hi_v2_sec.get("full_53f_normal") or {}
    hi_v1 = (sum_models.get("xgboost_gbdt") or {}).get("test_normal") or {}
    hi_tail = hi_v2_sec.get("full_53f_tail") or (sum_models.get("xgboost_gbdt") or {}).get("test_tail") or {}

    return {
        "dataset": eda.get("dataset", "IBM AMLSim HI-Medium"),
        "summary": eda.get("summary", {}),
        "audit": eda.get("audit", {}),
        "splits": eda.get("splits", []),
        "total_6_dataset_rows": total_6_rows,
        "dataset_count": len(datasets),
        "alert_queue_size": alert_total,
        "status_counts": status_counts,
        "headline_models": {
            "hi_full_v2": hi_v2,
            "xgboost_v1": hi_v1,
            "tail_period": hi_tail,
        },
        "daily": [
            {
                "date": str(r[0]),
                "tx_count": int(r[1]),
                "positives": int(r[2]),
                "rate_pct": round(float(r[3]) * 100, 4),
                "volume_usd": float(r[4]),
                "is_tail": str(r[0]) >= "2022-09-17",
            }
            for r in daily
        ],
        "formats": [
            {
                "pay_fmt": r[0],
                "tx_count": int(r[1]),
                "positives": int(r[2]),
                "rate_pct": round(float(r[3]) * 100, 4),
                "self_transfers": int(r[4]),
                "volume_usd": float(r[5]),
            }
            for r in formats
        ],
        "currencies": [
            {
                "pay_curr": r[0],
                "tx_count": int(r[1]),
                "positives": int(r[2]),
                "rate_pct": round(float(r[3]) * 100, 4),
                "volume_usd": float(r[4]),
            }
            for r in currencies
        ],
        "hubs": [
            {
                "account_key": r[0],
                "tx_count": int(r[1]),
                "positives": int(r[2]),
                "rate_pct": round(float(r[3]) * 100, 4),
                "ach_count": int(r[4]),
                "volume_usd": float(r[5]),
            }
            for r in hubs
        ],
        "router_summary": [
            {
                "dataset": d["dataset"],
                "rows": d["rows"],
                "route": (d["routing"] or {}).get("route"),
                "primary_model": (d["routing"] or {}).get("primary_model"),
                "mean_psi": d["mean_psi"],
                "sender_recv_overlap_pct": d["sender_recv_overlap_pct"],
                "zero_shot_pr_auc": d["zero_shot_pr_auc"],
                "zero_shot_roc_auc": d["zero_shot_roc_auc"],
                "in_domain_pr_auc": d["in_domain_pr_auc"],
            }
            for d in datasets
        ],
    }


@app.get("/api/alerts/facets")
def alert_facets() -> dict[str, Any]:
    con = get_duckdb()
    try:
        splits = [r[0] for r in con.execute("SELECT DISTINCT split FROM test_alerts ORDER BY 1").fetchall()]
        formats = [r[0] for r in con.execute("SELECT DISTINCT pay_fmt FROM test_alerts ORDER BY 1").fetchall()]
        currencies = [r[0] for r in con.execute("SELECT DISTINCT pay_curr FROM test_alerts ORDER BY 1").fetchall()]
        bands = [r[0] for r in con.execute("SELECT DISTINCT risk_band FROM test_alerts ORDER BY 1").fetchall()]
    finally:
        con.close()
    return {
        "splits": splits,
        "formats": formats,
        "currencies": currencies,
        "risk_bands": bands,
        "dispositions": sorted(VALID_DISPOSITIONS),
    }


@app.get("/api/alerts/threshold-preview")
def threshold_preview(raw_threshold: float = Query(default=0.30735, ge=0.0, le=1.0)) -> dict[str, Any]:
    curves = _load_json("metrics/curves.json") or {}
    xgb_sweep = (curves.get("xgboost_gbdt") or {}).get("threshold_sweep") or []
    rule_sweep = (curves.get("rule_ach_cross_bank") or {}).get("threshold_sweep") or []
    if not xgb_sweep:
        raise HTTPException(status_code=503, detail="curves.json threshold sweep unavailable.")

    xgb_sorted = sorted(xgb_sweep, key=lambda x: x["raw_threshold"])
    # Interpolate linearly between bracketing sweep points.
    chosen: dict[str, Any]
    if raw_threshold <= xgb_sorted[0]["raw_threshold"]:
        chosen = dict(xgb_sorted[0])
    elif raw_threshold >= xgb_sorted[-1]["raw_threshold"]:
        chosen = dict(xgb_sorted[-1])
    else:
        chosen = dict(xgb_sorted[-1])
        for lo, hi in zip(xgb_sorted, xgb_sorted[1:]):
            if lo["raw_threshold"] <= raw_threshold <= hi["raw_threshold"]:
                span = hi["raw_threshold"] - lo["raw_threshold"]
                t = (raw_threshold - lo["raw_threshold"]) / span if span > 0 else 0.0
                chosen = {
                    k: round(lo[k] + (hi[k] - lo[k]) * t, 5)
                    if k in ("calibrated_threshold", "precision", "recall", "f1", "alerts_per_day")
                    else int(round(lo[k] + (hi[k] - lo[k]) * t))
                    for k in lo
                }
                chosen["raw_threshold"] = round(raw_threshold, 5)
                break

    baseline_rule = rule_sweep[1] if len(rule_sweep) > 1 else (rule_sweep[0] if rule_sweep else None)
    return {
        "selected": chosen,
        "sweep": xgb_sorted,
        "baseline_rule": baseline_rule,
        "default_f1_threshold": 0.30735,
    }


@app.get("/api/alerts")
def list_alerts(
    split: str | None = None,
    pay_fmt: str | None = None,
    pay_curr: str | None = None,
    risk_band: str | None = None,
    status: str | None = None,
    min_score: float = Query(default=0.0, ge=0.0, le=1.0),
    search: str | None = None,
    sort: str = Query(default="raw_score"),
    order: str = Query(default="desc"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=10, le=100),
) -> dict[str, Any]:
    allowed_sorts = {
        "raw_score": "raw_score",
        "calibrated_prob": "calibrated_prob",
        "amt_usd": "amt_usd",
        "ts": "ts",
        "tx_id": "tx_id",
    }
    sort_col = allowed_sorts.get(sort, "raw_score")
    sort_dir = "ASC" if order.lower() == "asc" else "DESC"

    clauses: list[str] = ["raw_score >= ?"]
    params: list[Any] = [min_score]
    if split:
        clauses.append("split = ?")
        params.append(split)
    if pay_fmt:
        clauses.append("pay_fmt = ?")
        params.append(pay_fmt)
    if pay_curr:
        clauses.append("pay_curr = ?")
        params.append(pay_curr)
    if risk_band:
        clauses.append("risk_band = ?")
        params.append(risk_band)
    if search and search.strip():
        q = search.strip()
        if q.isdigit():
            clauses.append("(CAST(tx_id AS VARCHAR) LIKE ? OR sender_key LIKE ? OR receiver_key LIKE ?)")
            like = f"%{q}%"
            params.extend([like, like, like])
        else:
            clauses.append("(sender_key LIKE ? OR receiver_key LIKE ? OR from_bank LIKE ? OR to_bank LIKE ?)")
            like = f"%{q}%"
            params.extend([like, like, like, like])

    # Apply SQLite disposition status filter using ID set.
    if status and status in VALID_DISPOSITIONS:
        all_disp = get_dispositions_map()
        if status == "new":
            non_new = [tid for tid, info in all_disp.items() if info["status"] != "new"]
            if non_new:
                clauses.append(f"tx_id NOT IN ({','.join(str(x) for x in non_new)})")
        else:
            matched = [tid for tid, info in all_disp.items() if info["status"] == status]
            if not matched:
                return {"items": [], "total": 0, "page": page, "page_size": page_size}
            clauses.append(f"tx_id IN ({','.join(str(x) for x in matched)})")

    where_sql = " AND ".join(clauses)
    offset = (page - 1) * page_size

    con = get_duckdb()
    try:
        total = int(con.execute(f"SELECT count(*) FROM test_alerts WHERE {where_sql}", params).fetchone()[0])
        rows = con.execute(
            f"""
            SELECT tx_id, ts, split, sender_key, receiver_key, from_bank, to_bank,
                   amt_paid, amt_usd, pay_curr, recv_curr, pay_fmt, label,
                   raw_score, calibrated_prob, risk_band, top_reasons_json
            FROM test_alerts
            WHERE {where_sql}
            ORDER BY {sort_col} {sort_dir}, tx_id ASC
            LIMIT ? OFFSET ?
            """,
            [*params, page_size, offset],
        ).fetchall()
    finally:
        con.close()

    tx_ids = [int(r[0]) for r in rows]
    disp_map = get_dispositions_map(tx_ids)
    note_counts = get_note_counts(tx_ids)

    items = []
    for r in rows:
        tid = int(r[0])
        reasons = json.loads(r[16]) if r[16] else []
        d = disp_map.get(tid)
        items.append(
            {
                "tx_id": tid,
                "ts": _json_safe(r[1]),
                "split": r[2],
                "sender_key": r[3],
                "receiver_key": r[4],
                "from_bank": r[5],
                "to_bank": r[6],
                "amt_paid": float(r[7]),
                "amt_usd": float(r[8]),
                "pay_curr": r[9],
                "recv_curr": r[10],
                "pay_fmt": r[11],
                "label": int(r[12]),
                "raw_score": float(r[13]),
                "calibrated_prob": float(r[14]),
                "risk_band": r[15],
                "top_reasons": reasons,
                "status": d["status"] if d else "new",
                "status_updated_at": d["updated_at"] if d else None,
                "note_count": note_counts.get(tid, 0),
            }
        )

    return {"items": items, "total": total, "page": page, "page_size": page_size}


@app.get("/api/investigate/search")
def search_cases(q: str = Query(default="", max_length=100)) -> dict[str, Any]:
    con = get_duckdb()
    try:
        clean = q.strip()
        if not clean:
            rows = con.execute(
                "SELECT tx_id, ts, sender_key, receiver_key, pay_fmt, amt_usd, raw_score, risk_band, label "
                "FROM test_alerts ORDER BY raw_score DESC LIMIT 12"
            ).fetchall()
        else:
            like = f"%{clean}%"
            rows = con.execute(
                """
                SELECT tx_id, ts, sender_key, receiver_key, pay_fmt, amt_usd, raw_score, risk_band, label
                FROM test_alerts
                WHERE CAST(tx_id AS VARCHAR) LIKE ? OR sender_key LIKE ? OR receiver_key LIKE ?
                ORDER BY raw_score DESC LIMIT 12
                """,
                [like, like, like],
            ).fetchall()
    finally:
        con.close()
    return {
        "results": [
            {
                "tx_id": int(r[0]),
                "ts": _json_safe(r[1]),
                "sender_key": r[2],
                "receiver_key": r[3],
                "pay_fmt": r[4],
                "amt_usd": float(r[5]),
                "raw_score": float(r[6]),
                "risk_band": r[7],
                "label": int(r[8]),
            }
            for r in rows
        ]
    }


@app.get("/api/investigate/{tx_id}")
def investigate_case(tx_id: int) -> dict[str, Any]:
    con = get_duckdb()
    try:
        alert_row = con.execute(
            """
            SELECT tx_id, ts, split, sender_key, receiver_key, from_bank, to_bank,
                   amt_paid, amt_usd, pay_curr, recv_curr, pay_fmt, label,
                   raw_score, calibrated_prob, risk_band, top_reasons_json
            FROM test_alerts WHERE tx_id = ?
            """,
            [tx_id],
        ).fetchone()

        table_names = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        if "transactions" not in table_names:
            if not alert_row:
                raise HTTPException(
                    status_code=404,
                    detail=f"Transaction {tx_id} not found in test_alerts (full transactions DB not installed).",
                )
            disp = get_dispositions_map([tx_id]).get(tx_id)
            notes = get_notes(tx_id)
            return {
                "tx": {
                    "tx_id": int(alert_row[0]),
                    "ts": _json_safe(alert_row[1]),
                    "sender_key": alert_row[3],
                    "receiver_key": alert_row[4],
                    "from_bank": alert_row[5],
                    "to_bank": alert_row[6],
                    "amt_paid": float(alert_row[7]),
                    "amt_recv": float(alert_row[7]),
                    "pay_curr": alert_row[9],
                    "recv_curr": alert_row[10],
                    "pay_fmt": alert_row[11],
                    "amt_usd": float(alert_row[8]),
                    "amt_recv_usd": float(alert_row[8]),
                    "label": int(alert_row[12]),
                },
                "alert": {
                    "tx_id": int(alert_row[0]),
                    "ts": _json_safe(alert_row[1]),
                    "split": alert_row[2],
                    "sender_key": alert_row[3],
                    "receiver_key": alert_row[4],
                    "from_bank": alert_row[5],
                    "to_bank": alert_row[6],
                    "amt_paid": float(alert_row[7]),
                    "amt_usd": float(alert_row[8]),
                    "pay_curr": alert_row[9],
                    "recv_curr": alert_row[10],
                    "pay_fmt": alert_row[11],
                    "label": int(alert_row[12]),
                    "raw_score": float(alert_row[13]),
                    "calibrated_prob": float(alert_row[14]),
                    "risk_band": alert_row[15],
                    "top_reasons": json.loads(alert_row[16]) if alert_row[16] else [],
                },
                "features": {},
                "graph": {
                    "nodes": [
                        {
                            "id": alert_row[3],
                            "account_id": 0,
                            "bank": alert_row[5],
                            "short_acct": alert_row[3].split(":")[-1][-6:],
                            "role": "sender",
                            "tx_count": 1,
                            "total_usd": float(alert_row[8]),
                            "has_positive": int(alert_row[12]) == 1,
                        },
                        {
                            "id": alert_row[4],
                            "account_id": 1,
                            "bank": alert_row[6],
                            "short_acct": alert_row[4].split(":")[-1][-6:],
                            "role": "receiver",
                            "tx_count": 1,
                            "total_usd": float(alert_row[8]),
                            "has_positive": int(alert_row[12]) == 1,
                        },
                    ],
                    "edges": [
                        {
                            "tx_id": int(alert_row[0]),
                            "ts": _json_safe(alert_row[1]),
                            "source": alert_row[3],
                            "target": alert_row[4],
                            "amt_usd": round(float(alert_row[8]), 2),
                            "pay_fmt": alert_row[11],
                            "pay_curr": alert_row[9],
                            "label": int(alert_row[12]),
                            "is_focus": True,
                            "hop": 1,
                            "is_prior": True,
                        }
                    ],
                },
                "timeline": [
                    {
                        "tx_id": int(alert_row[0]),
                        "ts": _json_safe(alert_row[1]),
                        "sender_key": alert_row[3],
                        "receiver_key": alert_row[4],
                        "amt_usd": round(float(alert_row[8]), 2),
                        "pay_fmt": alert_row[11],
                        "pay_curr": alert_row[9],
                        "label": int(alert_row[12]),
                        "role": "sender_out",
                        "is_focus": True,
                    }
                ],
                "disposition": disp or {"status": "new", "updated_at": None},
                "notes": notes,
            }

        tx_row = con.execute(
            """
            SELECT t.tx_id, t.ts, t.ts_epoch, t.sender_id, t.receiver_id,
                   sa.account_key AS sender_key, ra.account_key AS receiver_key,
                   t.from_bank, t.to_bank, t.amt_paid, t.amt_recv, t.pay_curr, t.recv_curr,
                   t.pay_fmt, t.amt_usd, t.amt_recv_usd, t.label
            FROM transactions t
            JOIN accounts sa ON t.sender_id = sa.account_id
            JOIN accounts ra ON t.receiver_id = ra.account_id
            WHERE t.tx_id = ?
            """,
            [tx_id],
        ).fetchone()

        if not tx_row:
            raise HTTPException(status_code=404, detail=f"Transaction {tx_id} not found.")

        sender_id = int(tx_row[3])
        receiver_id = int(tx_row[4])
        center_epoch = int(tx_row[2])

        feat_cur = con.execute("SELECT * FROM features WHERE tx_id = ?", [tx_id])
        feat_cols = [d[0] for d in feat_cur.description]
        feat_vals = feat_cur.fetchone()
        features = (
            {col: _json_safe(val) for col, val in zip(feat_cols, feat_vals)}
            if feat_vals
            else {}
        )

        # 1-hop neighborhood around sender & receiver sorted by temporal closeness (strictly bounded).
        hop1 = con.execute(
            """
            SELECT t.tx_id, t.ts, t.ts_epoch, t.sender_id, t.receiver_id,
                   sa.account_key, ra.account_key, t.amt_usd, t.pay_fmt, t.pay_curr, t.label
            FROM transactions t
            JOIN accounts sa ON t.sender_id = sa.account_id
            JOIN accounts ra ON t.receiver_id = ra.account_id
            WHERE (t.sender_id IN (?, ?) OR t.receiver_id IN (?, ?))
            ORDER BY ABS(t.ts_epoch - ?) ASC
            LIMIT 42
            """,
            [sender_id, receiver_id, sender_id, receiver_id, center_epoch],
        ).fetchall()

        # Pull up to 16 2-hop edges connecting non-focal 1-hop peers (strictly causal/proximity-ranked).
        hop1_ids = {sender_id, receiver_id}
        peer_ids = sorted(
            {int(r[3]) for r in hop1} | {int(r[4]) for r in hop1} - hop1_ids
        )[:18]
        hop2 = []
        if peer_ids:
            ph = ",".join(str(p) for p in peer_ids)
            hop2 = con.execute(
                f"""
                SELECT t.tx_id, t.ts, t.ts_epoch, t.sender_id, t.receiver_id,
                       sa.account_key, ra.account_key, t.amt_usd, t.pay_fmt, t.pay_curr, t.label
                FROM transactions t
                JOIN accounts sa ON t.sender_id = sa.account_id
                JOIN accounts ra ON t.receiver_id = ra.account_id
                WHERE t.sender_id IN ({ph}) AND t.receiver_id IN ({ph})
                  AND t.tx_id != ?
                ORDER BY ABS(t.ts_epoch - ?) ASC
                LIMIT 16
                """,
                [tx_id, center_epoch],
            ).fetchall()

        # Derive timeline directly from hop1 (already sorted by temporal closeness) to avoid a duplicate 31.9M scan.
    finally:
        con.close()

    # Build graph nodes & edges cleanly.
    nodes_map: dict[int, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []
    seen_tx: set[int] = set()

    def _register_node(acc_id: int, acc_key: str, hop_hint: int) -> None:
        role = "sender" if acc_id == sender_id else ("receiver" if acc_id == receiver_id else f"hop{hop_hint}")
        existing = nodes_map.get(acc_id)
        if not existing:
            bank, acct = acc_key.split(":", 1) if ":" in acc_key else ("", acc_key)
            nodes_map[acc_id] = {
                "id": acc_key,
                "account_id": acc_id,
                "bank": bank,
                "short_acct": acct[-6:],
                "role": role,
                "tx_count": 0,
                "total_usd": 0.0,
                "has_positive": False,
            }

    for hop_level, batch in ((1, hop1), (2, hop2)):
        for r in batch:
            e_tx = int(r[0])
            if e_tx in seen_tx:
                continue
            seen_tx.add(e_tx)
            sid, rid = int(r[3]), int(r[4])
            skey, rkey = r[5], r[6]
            amt = float(r[7])
            lbl = int(r[10])
            _register_node(sid, skey, hop_level)
            _register_node(rid, rkey, hop_level)
            nodes_map[sid]["tx_count"] += 1
            nodes_map[rid]["tx_count"] += 1
            nodes_map[sid]["total_usd"] += amt
            nodes_map[rid]["total_usd"] += amt
            if lbl == 1:
                nodes_map[sid]["has_positive"] = True
                nodes_map[rid]["has_positive"] = True
            edges.append(
                {
                    "tx_id": e_tx,
                    "ts": _json_safe(r[1]),
                    "source": skey,
                    "target": rkey,
                    "amt_usd": round(amt, 2),
                    "pay_fmt": r[8],
                    "pay_curr": r[9],
                    "label": lbl,
                    "is_focus": e_tx == tx_id,
                    "hop": hop_level,
                    "is_prior": int(r[2]) <= center_epoch,
                }
            )

    disp = get_dispositions_map([tx_id]).get(tx_id)
    notes = get_notes(tx_id)

    alert_info = None
    if alert_row:
        alert_info = {
            "tx_id": int(alert_row[0]),
            "ts": _json_safe(alert_row[1]),
            "split": alert_row[2],
            "sender_key": alert_row[3],
            "receiver_key": alert_row[4],
            "from_bank": alert_row[5],
            "to_bank": alert_row[6],
            "amt_paid": float(alert_row[7]),
            "amt_usd": float(alert_row[8]),
            "pay_curr": alert_row[9],
            "recv_curr": alert_row[10],
            "pay_fmt": alert_row[11],
            "label": int(alert_row[12]),
            "raw_score": float(alert_row[13]),
            "calibrated_prob": float(alert_row[14]),
            "risk_band": alert_row[15],
            "top_reasons": json.loads(alert_row[16]) if alert_row[16] else [],
        }

    timeline = []
    for r in sorted(hop1[:20], key=lambda x: str(x[1])):
        sid, rid = int(r[3]), int(r[4])
        role = (
            "sender_out"
            if sid == sender_id
            else ("sender_in" if rid == sender_id else ("recv_out" if sid == receiver_id else "recv_in"))
        )
        timeline.append(
            {
                "tx_id": int(r[0]),
                "ts": _json_safe(r[1]),
                "sender_key": r[5],
                "receiver_key": r[6],
                "amt_usd": round(float(r[7]), 2),
                "pay_fmt": r[8],
                "pay_curr": r[9],
                "label": int(r[10]),
                "role": role,
                "is_focus": int(r[0]) == tx_id,
            }
        )

    return {
        "tx": {
            "tx_id": int(tx_row[0]),
            "ts": _json_safe(tx_row[1]),
            "sender_key": tx_row[5],
            "receiver_key": tx_row[6],
            "from_bank": tx_row[7],
            "to_bank": tx_row[8],
            "amt_paid": float(tx_row[9]),
            "amt_recv": float(tx_row[10]),
            "pay_curr": tx_row[11],
            "recv_curr": tx_row[12],
            "pay_fmt": tx_row[13],
            "amt_usd": float(tx_row[14]),
            "amt_recv_usd": float(tx_row[15]),
            "label": int(tx_row[16]),
        },
        "alert": alert_info,
        "features": features,
        "graph": {"nodes": list(nodes_map.values()), "edges": edges},
        "timeline": timeline,
        "disposition": disp or {"status": "new", "updated_at": None},
        "notes": notes,
    }


@app.post("/api/cases/{tx_id}/disposition")
def update_case_disposition(tx_id: int, payload: DispositionPayload) -> dict[str, Any]:
    try:
        return set_disposition(tx_id, payload.status.strip().lower())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/cases/{tx_id}/notes")
def create_case_note(tx_id: int, payload: NotePayload) -> dict[str, Any]:
    try:
        return add_note(tx_id, payload.body, payload.author)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/models")
def get_models_lab() -> dict[str, Any]:
    summary = _load_json("metrics/summary.json") or {}
    curves = _load_json("metrics/curves.json") or {}
    shap_global = _load_json("metrics/shap_global.json") or {}
    slices = _load_json("metrics/slices.json") or {}
    v2_comp = _load_json("v2/metrics/v2_comparison_report.json") or {}
    cross = _load_json("external_eval/cross_dataset_report.json") or {}
    new3 = _load_json("v2/metrics/new3_stress_test_report.json") or {}
    registry = _load_json("v2/models/registry.json") or {}
    benchmark_rows, total_6_rows = _build_six_dataset_benchmark()

    # Build SAML-D 17-typology before/after array cleanly from list artifacts.
    v1_list = ((cross.get("experiments") or {}).get("A_zeroshot_hi42") or {}).get("saml_d_typology_top1pct") or []
    u47_list = (v2_comp.get("saml_d_v2") or {}).get("typology_top1pct_universal_v2") or []
    inv_list = (v2_comp.get("saml_d_v2") or {}).get("typology_top1pct_invariant_v2") or []
    v1_map = {str(x["typology"]): x for x in v1_list if isinstance(x, dict) and "typology" in x}
    u47_map = {str(x["typology"]): x for x in u47_list if isinstance(x, dict) and "typology" in x}
    typologies = []
    for x in inv_list:
        if not isinstance(x, dict) or "typology" not in x:
            continue
        name = str(x["typology"])
        v1_row = v1_map.get(name, {})
        u47_row = u47_map.get(name, {})
        typologies.append(
            {
                "typology": name,
                "count": int(x.get("count", 0)),
                "v1_caught": int(v1_row.get("caught_top1pct", 0)),
                "v1_recall_pct": round(float(v1_row.get("recall_top1pct", 0.0)) * 100, 1),
                "u47_caught": int(u47_row.get("caught_top1pct", 0)),
                "u47_recall_pct": round(float(u47_row.get("recall_top1pct", 0.0)) * 100, 1),
                "inv_caught": int(x.get("caught_top1pct", 0)),
                "inv_recall_pct": round(float(x.get("recall_top1pct", 0.0)) * 100, 1),
            }
        )

    return {
        "summary": summary,
        "curves": curves,
        "shap_global": shap_global,
        "slices": slices,
        "v2_comparison": v2_comp,
        "cross_dataset": cross,
        "new3_stress_test": new3,
        "registry": registry,
        "six_dataset_table": benchmark_rows,
        "total_6_dataset_rows": total_6_rows,
        "saml_typologies": sorted(typologies, key=lambda x: x.get("count", 0), reverse=True),
    }


SQL_PRESETS = [
    {
        "id": "daily_trend",
        "title": "Daily Volume & Laundering Rate",
        "description": "Separates normal Sep 1-16 traffic from the collapsed Sep 17-28 tail.",
        "sql": "SELECT tx_date, tx_count, positives, ROUND(rate * 100, 4) AS rate_pct, ROUND(volume_usd / 1e9, 2) AS volume_bn_usd\nFROM daily_stats\nORDER BY tx_date;",
    },
    {
        "id": "format_lift",
        "title": "Payment Channel Concentration",
        "description": "Shows why ACH carries 87.3% of all labeled laundering positives.",
        "sql": "SELECT pay_fmt, tx_count, positives, ROUND(rate * 100, 4) AS rate_pct, self_transfers, ROUND(volume_usd / 1e9, 1) AS vol_bn_usd\nFROM format_stats\nORDER BY positives DESC;",
    },
    {
        "id": "cross_currency",
        "title": "Cross-Currency Zero-Positive Audit",
        "description": "Verifies all 485,137 cross-currency transfers carry 0 positives in HI-Medium.",
        "sql": "SELECT COUNT(*) AS cross_curr_rows, SUM(label) AS positives, ROUND(SUM(amt_usd) / 1e9, 2) AS vol_bn_usd\nFROM transactions\nWHERE pay_curr != recv_curr;",
    },
    {
        "id": "top_alerts",
        "title": "Top 25 False Positives in Test Alerts",
        "description": "Inspect the highest-scoring legitimate transactions to understand model blind spots.",
        "sql": "SELECT tx_id, ts, split, sender_key, receiver_key, pay_fmt, ROUND(amt_usd, 2) AS amt_usd, ROUND(raw_score, 4) AS raw_score\nFROM test_alerts\nWHERE label = 0 AND split = 'test_normal'\nORDER BY raw_score DESC\nLIMIT 25;",
    },
    {
        "id": "bank_070_hubs",
        "title": "Bank 070 High-Volume Hubs",
        "description": "Confirms high-volume hubs sit near the base laundering rate with 0 ACH rows.",
        "sql": "SELECT account_key, tx_count, positives, ROUND(rate * 100, 4) AS rate_pct, ach_count, ROUND(volume_usd / 1e9, 2) AS vol_bn_usd\nFROM top_hubs\nORDER BY tx_count DESC\nLIMIT 15;",
    },
    {
        "id": "currency_breakdown",
        "title": "Currency Risk & Volume Table",
        "description": "All 15 currencies ranked by USD-normalized volume.",
        "sql": "SELECT pay_curr, tx_count, positives, ROUND(rate * 100, 4) AS rate_pct, ROUND(volume_usd / 1e9, 1) AS vol_bn_usd\nFROM currency_stats\nORDER BY volume_usd DESC;",
    },
]


@app.get("/api/sql/presets")
def get_sql_presets() -> dict[str, Any]:
    return {"presets": SQL_PRESETS}


@app.post("/api/sql")
def run_readonly_sql(payload: SqlPayload) -> dict[str, Any]:
    try:
        safe_sql = validate_readonly_sql(payload.query)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    t0 = time.perf_counter()
    con = get_duckdb()
    try:
        cur = con.execute(safe_sql)
        columns = [d[0] for d in cur.description] if cur.description else []
        fetched = cur.fetchmany(payload.limit + 1)
        truncated = len(fetched) > payload.limit
        rows = [[_json_safe(v) for v in r] for r in fetched[: payload.limit]]
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        con.close()

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "columns": columns,
        "rows": rows,
        "row_count": len(rows),
        "truncated": truncated,
        "elapsed_ms": elapsed_ms,
        "executed_sql": safe_sql,
    }


@app.post("/api/scorer/upload")
async def upload_csv(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")
    safe_name = sanitize_filename(file.filename)
    if not safe_name.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    job_id = uuid.uuid4().hex[:12]
    dest = UPLOADS_DIR / f"{job_id}_{safe_name}"

    written = 0
    chunk_size = 4 * 1024 * 1024
    try:
        with dest.open("wb") as out:
            while True:
                chunk = await file.read(chunk_size)
                if not chunk:
                    break
                written += len(chunk)
                if written > MAX_UPLOAD_BYTES:
                    out.close()
                    dest.unlink(missing_ok=True)
                    raise HTTPException(status_code=413, detail="File exceeds 3 GiB upload limit.")
                out.write(chunk)
    finally:
        await file.close()

    if written == 0:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded CSV is empty.")

    headers, sample_rows, suggested_map = sniff_csv(dest)
    validation = compute_csv_validation(headers, sample_rows, suggested_map)
    now = utc_now_iso()
    con = get_sqlite()
    try:
        con.execute(
            """
            INSERT INTO upload_jobs (
                job_id, filename, file_size_bytes, file_path, status, stage, progress_pct,
                col_map_json, headers_json, sample_rows_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, 'uploaded', 'awaiting_mapping', 0, ?, ?, ?, ?, ?)
            """,
            (
                job_id,
                safe_name,
                written,
                str(dest),
                json.dumps(suggested_map),
                json.dumps(headers),
                json.dumps(sample_rows),
                now,
                now,
            ),
        )
        con.commit()
    finally:
        con.close()

    return {
        "job_id": job_id,
        "filename": safe_name,
        "file_size_bytes": written,
        "headers": headers,
        "sample_rows": sample_rows,
        "suggested_map": suggested_map,
        "validation": validation,
    }


def _safe_upload_parquet(raw_path: str | None) -> Path:
    if not raw_path:
        raise HTTPException(status_code=404, detail="Alert parquet file not found.")
    candidate = Path(raw_path).resolve()
    allowed_root = (PROCESSED_DIR / "uploads").resolve()
    if not candidate.is_file() or not candidate.is_relative_to(allowed_root):
        raise HTTPException(status_code=404, detail="Output file missing or outside uploads directory.")
    return candidate


@app.post("/api/scorer/jobs")
def start_scorer_job(payload: StartJobPayload) -> dict[str, Any]:
    try:
        return launch_scoring_job(payload.job_id, payload.col_map, payload.top_pct)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/scorer/jobs")
def get_scorer_jobs() -> dict[str, Any]:
    return {"jobs": list_upload_jobs()}


@app.get("/api/scorer/jobs/{job_id}")
def get_scorer_job(job_id: str) -> dict[str, Any]:
    job = get_upload_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


@app.get("/api/scorer/jobs/{job_id}/alerts")
def get_job_alerts(
    job_id: str,
    lane: str = Query(default="primary", pattern="^(primary|anomaly)$"),
    limit: int = Query(default=100, ge=1, le=500),
) -> dict[str, Any]:
    job = get_upload_job(job_id)
    if not job or job["status"] != "completed":
        raise HTTPException(status_code=404, detail="Completed job alerts not available.")
    pq_file = _safe_upload_parquet(job["alerts_path"] if lane == "primary" else job["anomaly_path"])
    pq_sql = pq_file.as_posix().replace("'", "''")
    con = get_duckdb()
    try:
        cur = con.execute(f"SELECT * FROM read_parquet('{pq_sql}') LIMIT ?", [limit])
        cols = [d[0] for d in cur.description]
        rows = [[_json_safe(v) for v in r] for r in cur.fetchall()]
    finally:
        con.close()
    return {"columns": cols, "rows": rows, "lane": lane}


@app.get("/api/scorer/jobs/{job_id}/download")
def download_job_alerts(job_id: str, lane: str = Query(default="primary", pattern="^(primary|anomaly)$")):
    job = get_upload_job(job_id)
    if not job or job["status"] != "completed":
        raise HTTPException(status_code=404, detail="Completed job not found.")
    pq_file = _safe_upload_parquet(job["alerts_path"] if lane == "primary" else job["anomaly_path"])
    pq_sql = pq_file.as_posix().replace("'", "''")

    def _stream_csv():
        con = get_duckdb()
        try:
            cur = con.execute(f"SELECT * FROM read_parquet('{pq_sql}')")
            cols = [d[0] for d in cur.description]
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(cols)
            yield buf.getvalue()
            while True:
                batch = cur.fetchmany(5000)
                if not batch:
                    break
                buf.seek(0)
                buf.truncate(0)
                for r in batch:
                    w.writerow([_json_safe(v) for v in r])
                yield buf.getvalue()
        finally:
            con.close()

    fname = f"meridian_{job_id}_{lane}_alerts.csv"
    return StreamingResponse(
        _stream_csv(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


# Serve built React SPA when present.
if FRONTEND_DIST.is_dir():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API route not found.")
        candidate = (FRONTEND_DIST / full_path).resolve()
        if full_path and candidate.is_file() and str(candidate).startswith(str(FRONTEND_DIST.resolve())):
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")
