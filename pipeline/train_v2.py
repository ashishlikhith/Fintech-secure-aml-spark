"""Resumable v2 training, specialist ensemble, router evaluation, and v1-vs-v2 comparison."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from pipeline.anomaly import blend_rank_scores, fit_score_unsupervised_ensemble
from pipeline.config import (
    ARTIFACTS_DIR,
    CATEGORICAL_FEATURES,
    CLEAN_PARQUET_PATH,
    EXTRA_FEATURES_PARQUET_PATH,
    FEATURE_LABELS,
    FEATURES_PARQUET_PATH,
    HI_TRAIN_STATS_JSON,
    INVARIANT_FEATURES_V2,
    MODEL_FEATURES_V2,
    MODEL_REGISTRY_JSON,
    PROCESSED_DIR,
    SCHEMA_DEPENDENT_FEATURES,
    SIMULATOR_SENSITIVE_FEATURES,
    TEST_NORMAL_START,
    TEST_TAIL_START,
    UNIVERSAL_FEATURES_V2,
    V2_METRICS_DIR,
    V2_MODELS_DIR,
    V2_REPORT_JSON,
    VAL_START,
    ensure_dirs,
)
from pipeline.cross_dataset_eval import (
    PAYSIM_DIR,
    PAYSIM_TEST_START,
    SAML_DIR,
    SAML_TEST_START,
    _metrics,
    _saml_typology_breakdown,
)
from pipeline.ingest import connect_duckdb
from pipeline.router import (
    compute_hi_reference_stats,
    inspect_dataset,
    load_v2_matrix,
    rank_budget_alerts,
    select_strategy,
)
from pipeline.train import _best_f1_threshold, _confusion_at, _precision_recall_at_k

TIMINGS_V2_PATH = V2_MODELS_DIR / "_timings.json"
CAT_SET = set(CATEGORICAL_FEATURES)


def _save_meta(name: str, payload: dict[str, Any]) -> None:
    V2_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(TIMINGS_V2_PATH.read_text(encoding="utf-8")) if TIMINGS_V2_PATH.is_file() else {}
    data[name] = payload
    TIMINGS_V2_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _load_meta() -> dict[str, Any]:
    return json.loads(TIMINGS_V2_PATH.read_text(encoding="utf-8")) if TIMINGS_V2_PATH.is_file() else {}


def _feat_types(cols: list[str]) -> list[str]:
    return ["c" if c in CAT_SET else "q" for c in cols]


def _train_xgb_v2(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    cols: list[str],
    num_rounds: int = 120,
    lr: float = 0.09,
    max_depth: int = 6,
    min_child_weight: float = 10.0,
    subsample: float = 0.8,
) -> tuple[xgb.Booster, int]:
    ft = _feat_types(cols)
    has_cat = "c" in ft
    dtr = xgb.DMatrix(X_tr, label=y_tr, feature_names=cols, feature_types=ft, enable_categorical=has_cat)
    dva = xgb.DMatrix(X_va, label=y_va, feature_names=cols, feature_types=ft, enable_categorical=has_cat)
    params = {
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "tree_method": "hist",
        "max_bin": 128,
        "max_depth": max_depth,
        "learning_rate": lr,
        "subsample": subsample,
        "colsample_bytree": 0.8,
        "min_child_weight": min_child_weight,
        "reg_lambda": 2.0,
        "nthread": 4,
        "seed": 42,
    }
    model = xgb.train(
        params,
        dtr,
        num_boost_round=num_rounds,
        evals=[(dva, "val")],
        early_stopping_rounds=20,
        verbose_eval=25,
    )
    return model, int(model.best_iteration + 1)


def _train_xgb_from_parquet(
    cols: list[str],
    tr_where: str,
    va_where: str,
    cats: set[str] | None = None,
    num_rounds: int = 90,
    lr: float = 0.12,
    max_depth: int = 6,
    min_child_weight: float = 10.0,
    subsample: float = 0.75,
) -> tuple[xgb.Booster, int, np.ndarray, np.ndarray, int, int]:
    ft = _feat_types(cols)
    has_cat = "c" in ft
    _, X_tr, y_tr = load_v2_matrix(FEATURES_PARQUET_PATH, EXTRA_FEATURES_PARQUET_PATH, cols, tr_where, cats)
    n_tr, pos_tr = len(y_tr), int(y_tr.sum())
    dtr = xgb.DMatrix(X_tr, label=y_tr, feature_names=cols, feature_types=ft, enable_categorical=has_cat)
    del X_tr, y_tr; gc.collect()

    _, X_va, y_va = load_v2_matrix(FEATURES_PARQUET_PATH, EXTRA_FEATURES_PARQUET_PATH, cols, va_where, cats)
    dva = xgb.DMatrix(X_va, label=y_va, feature_names=cols, feature_types=ft, enable_categorical=has_cat)
    params = {
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "tree_method": "hist",
        "max_bin": 128,
        "max_depth": max_depth,
        "learning_rate": lr,
        "subsample": subsample,
        "colsample_bytree": 0.8,
        "min_child_weight": min_child_weight,
        "reg_lambda": 2.0,
        "nthread": 4,
        "seed": 42,
    }
    model = xgb.train(
        params,
        dtr,
        num_boost_round=num_rounds,
        evals=[(dva, "val")],
        early_stopping_rounds=20,
        verbose_eval=25,
    )
    del dtr, dva; gc.collect()
    return model, int(model.best_iteration + 1), X_va, y_va, n_tr, pos_tr


def _predict_xgb(model: xgb.Booster, ntree: int, cols: list[str], X: np.ndarray) -> np.ndarray:
    ft = _feat_types(cols)
    dm = xgb.DMatrix(X, feature_names=cols, feature_types=ft, enable_categorical=("c" in ft))
    return model.predict(dm, iteration_range=(0, ntree)).astype(np.float32)


def _top_gain(model: xgb.Booster, cols: list[str], k: int = 12) -> list[dict[str, Any]]:
    gm = model.get_score(importance_type="gain")
    tot = sum(gm.values()) or 1.0
    rows = [{"feature": f, "label": FEATURE_LABELS.get(f, f), "gain_share": round(gm.get(f, 0.0) / tot, 4)} for f in cols]
    rows.sort(key=lambda r: -r["gain_share"])
    return rows[:k]


def _budget_metrics(y: np.ndarray, scores: np.ndarray, pcts: tuple[float, ...] = (0.1, 0.25, 0.5, 1.0)) -> dict[str, Any]:
    out = {}
    for pct in pcts:
        mask = rank_budget_alerts(scores, top_pct=pct)
        tp = int(np.count_nonzero(mask & (y == 1)))
        alerts = int(np.count_nonzero(mask))
        pos = int(np.count_nonzero(y == 1))
        out[f"top_{pct:g}pct"] = {
            "alerts": alerts,
            "tp": tp,
            "precision": round(tp / alerts, 4) if alerts else 0.0,
            "recall": round(tp / pos, 4) if pos else 0.0,
        }
    return out


def step_stats() -> None:
    """Build HI-Medium train-only drift reference and test unsupervised router on all 3 datasets."""
    ensure_dirs()
    t0 = perf_counter()
    stats = compute_hi_reference_stats(
        FEATURES_PARQUET_PATH,
        EXTRA_FEATURES_PARQUET_PATH,
        f"f.ts < TIMESTAMP '{VAL_START}'",
        HI_TRAIN_STATS_JSON,
    )
    print(f"[stats] Saved {HI_TRAIN_STATS_JSON.name} ({stats['sample_rows']:,} sample rows, {perf_counter() - t0:.1f}s)")

    profiles = {}
    for name, clean_pq, feat_pq, ext_pq, hb, hc in (
        ("HI-Medium", CLEAN_PARQUET_PATH, FEATURES_PARQUET_PATH, EXTRA_FEATURES_PARQUET_PATH, True, True),
        ("SAML-D", SAML_DIR / "transactions.parquet", SAML_DIR / "features.parquet", SAML_DIR / "extra_features.parquet", True, True),
        ("PaySim", PAYSIM_DIR / "transactions.parquet", PAYSIM_DIR / "features.parquet", PAYSIM_DIR / "extra_features.parquet", False, False),
    ):
        prof = inspect_dataset(clean_pq, feat_pq, ext_pq, dataset_name=name, has_bank_ids=hb, has_currencies=hc)
        route = select_strategy(prof)
        profiles[name] = {"profile": prof, "routing": route}
        print(
            f"  [{name}] route={route['route']} | unseen_fmt={prof['unseen_pay_fmt_pct']}% "
            f"| single_sender={prof['single_tx_sender_pct']}% | PSI={prof['mean_feature_psi']:.3f} "
            f"| tail_drop={prof['tail_volume_drop_flag']}"
        )
    (V2_METRICS_DIR / "routing_check.json").write_text(json.dumps(profiles, indent=2), encoding="utf-8")


def step_primary() -> None:
    """Train HI-Medium full v2 (53f) XGBoost hist GBDT on all 21.15M train rows."""
    ensure_dirs()
    t0 = perf_counter()
    model, ntree, X_va, y_va, n_tr, pos_tr = _train_xgb_from_parquet(
        MODEL_FEATURES_V2,
        f"f.ts < TIMESTAMP '{VAL_START}'",
        f"f.ts >= TIMESTAMP '{VAL_START}' AND f.ts < TIMESTAMP '{TEST_NORMAL_START}'",
        cats=CAT_SET,
        num_rounds=90,
        lr=0.12,
        max_depth=6,
        subsample=0.75,
    )
    print(f"[hi_full_v2] train={n_tr:,} pos={pos_tr:,} | val={len(y_va):,} pos={int(y_va.sum()):,}")
    val_p = _predict_xgb(model, ntree, MODEL_FEATURES_V2, X_va)
    ap = float(average_precision_score(y_va, val_p))
    roc = float(roc_auc_score(y_va, val_p))
    thr, best_f1 = _best_f1_threshold(y_va, val_p)
    cal = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(val_p.astype(np.float64), y_va.astype(np.float64))
    model.save_model(str(V2_MODELS_DIR / "hi_full_v2.json"))
    joblib.dump(cal, V2_MODELS_DIR / "hi_full_v2_calibrator.joblib")
    meta = {
        "feature_count": len(MODEL_FEATURES_V2),
        "best_iteration": ntree,
        "val_pr_auc": round(ap, 5),
        "val_roc_auc": round(roc, 5),
        "val_threshold": round(thr, 6),
        "val_best_f1": round(best_f1, 5),
        "top_features": _top_gain(model, MODEL_FEATURES_V2, 12),
        "seconds": round(perf_counter() - t0, 1),
    }
    _save_meta("hi_full_v2", meta)
    print(f"[hi_full_v2] iter={ntree} val PR-AUC={ap:.5f} ROC={roc:.5f} F1={best_f1:.5f} ({meta['seconds']}s)")


def step_specialists() -> None:
    """Train targeted HI-Medium specialists to address non-ACH (0% recall) and Hub (0% recall) slices."""
    ensure_dirs()
    # 1. Non-ACH specialist (pay_fmt_id != 0): removes ACH's 0.79% base rate dominance.
    t0 = perf_counter()
    m_na, n_na, X_va, y_va, n_tr, pos_tr = _train_xgb_from_parquet(
        MODEL_FEATURES_V2,
        f"f.ts < TIMESTAMP '{VAL_START}' AND f.pay_fmt_id != 0",
        f"f.ts >= TIMESTAMP '{VAL_START}' AND f.ts < TIMESTAMP '{TEST_NORMAL_START}' AND f.pay_fmt_id != 0",
        cats=CAT_SET,
        num_rounds=90,
        lr=0.10,
        max_depth=6,
        min_child_weight=5.0,
        subsample=0.75,
    )
    print(f"[hi_non_ach_v2] train={n_tr:,} pos={pos_tr:,} | val={len(y_va):,} pos={int(y_va.sum()):,}")
    vp = _predict_xgb(m_na, n_na, MODEL_FEATURES_V2, X_va)
    ap_na = float(average_precision_score(y_va, vp))
    roc_na = float(roc_auc_score(y_va, vp))
    thr_na, f1_na = _best_f1_threshold(y_va, vp)
    m_na.save_model(str(V2_MODELS_DIR / "hi_non_ach_v2.json"))
    meta_na = {
        "feature_count": len(MODEL_FEATURES_V2),
        "best_iteration": n_na,
        "val_pr_auc": round(ap_na, 5),
        "val_roc_auc": round(roc_na, 5),
        "val_threshold": round(thr_na, 6),
        "val_best_f1": round(f1_na, 5),
        "top_features": _top_gain(m_na, MODEL_FEATURES_V2, 10),
        "seconds": round(perf_counter() - t0, 1),
    }
    _save_meta("hi_non_ach_v2", meta_na)
    print(f"[hi_non_ach_v2] iter={n_na} val PR-AUC={ap_na:.5f} ROC={roc_na:.5f} F1={f1_na:.5f} ({meta_na['seconds']}s)")
    del X_va, y_va, m_na; gc.collect()

    # 2. Hub account specialist (sender_prior_tx >= 1000).
    t1 = perf_counter()
    m_hb, n_hb, X_va, y_va, n_tr, pos_tr = _train_xgb_from_parquet(
        MODEL_FEATURES_V2,
        f"f.ts < TIMESTAMP '{VAL_START}' AND f.sender_prior_tx >= 1000",
        f"f.ts >= TIMESTAMP '{VAL_START}' AND f.ts < TIMESTAMP '{TEST_NORMAL_START}' AND f.sender_prior_tx >= 1000",
        cats=CAT_SET,
        num_rounds=100,
        lr=0.10,
        max_depth=6,
        min_child_weight=5.0,
        subsample=0.8,
    )
    print(f"[hi_hub_v2] train={n_tr:,} pos={pos_tr:,} | val={len(y_va):,} pos={int(y_va.sum()):,}")
    vp = _predict_xgb(m_hb, n_hb, MODEL_FEATURES_V2, X_va)
    ap_hb = float(average_precision_score(y_va, vp))
    roc_hb = float(roc_auc_score(y_va, vp))
    thr_hb, f1_hb = _best_f1_threshold(y_va, vp)
    m_hb.save_model(str(V2_MODELS_DIR / "hi_hub_v2.json"))
    meta_hb = {
        "feature_count": len(MODEL_FEATURES_V2),
        "best_iteration": n_hb,
        "val_pr_auc": round(ap_hb, 5),
        "val_roc_auc": round(roc_hb, 5),
        "val_threshold": round(thr_hb, 6),
        "val_best_f1": round(f1_hb, 5),
        "top_features": _top_gain(m_hb, MODEL_FEATURES_V2, 10),
        "seconds": round(perf_counter() - t1, 1),
    }
    _save_meta("hi_hub_v2", meta_hb)
    print(f"[hi_hub_v2] iter={n_hb} val PR-AUC={ap_hb:.5f} ROC={roc_hb:.5f} F1={f1_hb:.5f} ({meta_hb['seconds']}s)")


def step_universal() -> None:
    """Train HI-Medium-only Universal v2 (47f: zero schema cols + 11 new causal graph/inflow features)."""
    ensure_dirs()
    t0 = perf_counter()
    model, ntree, X_va, y_va, n_tr, pos_tr = _train_xgb_from_parquet(
        UNIVERSAL_FEATURES_V2,
        f"f.ts < TIMESTAMP '{VAL_START}'",
        f"f.ts >= TIMESTAMP '{VAL_START}' AND f.ts < TIMESTAMP '{TEST_NORMAL_START}'",
        num_rounds=85,
        lr=0.12,
        max_depth=6,
        subsample=0.75,
    )
    print(f"[universal_hi_v2] train={n_tr:,} pos={pos_tr:,}")
    vp = _predict_xgb(model, ntree, UNIVERSAL_FEATURES_V2, X_va)
    ap = float(average_precision_score(y_va, vp))
    roc = float(roc_auc_score(y_va, vp))
    thr, best_f1 = _best_f1_threshold(y_va, vp)
    model.save_model(str(V2_MODELS_DIR / "universal_hi_v2.json"))
    meta = {
        "feature_count": len(UNIVERSAL_FEATURES_V2),
        "best_iteration": ntree,
        "val_pr_auc": round(ap, 5),
        "val_roc_auc": round(roc, 5),
        "val_threshold": round(thr, 6),
        "val_best_f1": round(best_f1, 5),
        "top_features": _top_gain(model, UNIVERSAL_FEATURES_V2, 12),
        "seconds": round(perf_counter() - t0, 1),
    }
    _save_meta("universal_hi_v2", meta)
    print(f"[universal_hi_v2] iter={ntree} val PR-AUC={ap:.5f} ROC={roc:.5f} F1={best_f1:.5f} ({meta['seconds']}s)")


def step_invariant() -> None:
    """Train de-shortcutted Universal Invariant model (40f) dropping simulator-inverted features."""
    ensure_dirs()
    t0 = perf_counter()
    model, ntree, X_va, y_va, n_tr, pos_tr = _train_xgb_from_parquet(
        INVARIANT_FEATURES_V2,
        f"f.ts < TIMESTAMP '{VAL_START}'",
        f"f.ts >= TIMESTAMP '{VAL_START}' AND f.ts < TIMESTAMP '{TEST_NORMAL_START}'",
        num_rounds=85,
        lr=0.12,
        max_depth=6,
        subsample=0.75,
    )
    print(f"[universal_hi_invariant] train={n_tr:,} pos={pos_tr:,}")
    vp = _predict_xgb(model, ntree, INVARIANT_FEATURES_V2, X_va)
    ap = float(average_precision_score(y_va, vp))
    roc = float(roc_auc_score(y_va, vp))
    thr, best_f1 = _best_f1_threshold(y_va, vp)
    model.save_model(str(V2_MODELS_DIR / "universal_hi_invariant.json"))
    meta = {
        "feature_count": len(INVARIANT_FEATURES_V2),
        "best_iteration": ntree,
        "val_pr_auc": round(ap, 5),
        "val_roc_auc": round(roc, 5),
        "val_threshold": round(thr, 6),
        "val_best_f1": round(best_f1, 5),
        "top_features": _top_gain(model, INVARIANT_FEATURES_V2, 12),
        "seconds": round(perf_counter() - t0, 1),
    }
    _save_meta("universal_hi_invariant", meta)
    print(f"[universal_hi_invariant] iter={ntree} val PR-AUC={ap:.5f} ROC={roc:.5f} F1={best_f1:.5f} ({meta['seconds']}s)")


def _load_booster(name: str, meta: dict[str, Any]) -> tuple[xgb.Booster, int]:
    b = xgb.Booster()
    b.load_model(str(V2_MODELS_DIR / f"{name}.json"))
    return b, int(meta[name]["best_iteration"])


def _slice_eval(scores: np.ndarray, y: np.ndarray, thr: float, feat_pq: Path, clean_pq: Path, where_sql: str) -> dict[str, Any]:
    con = connect_duckdb()
    tbl = con.execute(
        f"""
        SELECT t.pay_fmt,
               CASE WHEN f.sender_prior_tx >= 1000 THEN 'Hub (>=1k prior tx)' ELSE 'Regular (<1k prior tx)' END AS account_type
        FROM '{feat_pq}' f
        JOIN '{clean_pq}' t ON f.tx_id = t.tx_id
        WHERE {where_sql}
        ORDER BY f.tx_id
        """
    ).to_arrow_table()
    con.close()
    out: dict[str, list[dict[str, Any]]] = {}
    for col in ("pay_fmt", "account_type"):
        vals = tbl[col].to_numpy()
        rows = []
        for v in pd.unique(vals):
            mask = vals == v
            yy, ss = y[mask], scores[mask]
            pos = int(np.count_nonzero(yy == 1))
            cm = _confusion_at(yy, ss, thr)
            ap = float(average_precision_score(yy, ss)) if 0 < pos < len(yy) else None
            rows.append({
                "slice": str(v),
                "rows": int(len(yy)),
                "positives": pos,
                "pr_auc": round(ap, 5) if ap is not None else None,
                "precision": round(cm["precision"], 4),
                "recall": round(cm["recall"], 4),
                "f1": round(cm["f1"], 4),
                "tp": cm["tp"],
                "fp": cm["fp"],
                "fn": cm["fn"],
            })
        rows.sort(key=lambda r: (-r["positives"], -r["rows"]))
        out[col] = rows
    return out


def step_eval() -> None:
    """Evaluate all v2 models, specialists, hybrid router, and improved unsupervised ensemble."""
    ensure_dirs()
    meta = _load_meta()
    t0 = perf_counter()

    m_full, n_full = _load_booster("hi_full_v2", meta)
    m_na, n_na = _load_booster("hi_non_ach_v2", meta)
    m_hb, n_hb = _load_booster("hi_hub_v2", meta)
    m_uni, n_uni = _load_booster("universal_hi_v2", meta)
    m_inv, n_inv = _load_booster("universal_hi_invariant", meta)
    cal_full = joblib.load(V2_MODELS_DIR / "hi_full_v2_calibrator.joblib")

    routing = json.loads((V2_METRICS_DIR / "routing_check.json").read_text(encoding="utf-8"))
    v1_summary = json.loads((ARTIFACTS_DIR / "metrics" / "summary.json").read_text(encoding="utf-8"))
    v1_ext = json.loads((ARTIFACTS_DIR / "external_eval" / "cross_dataset_report.json").read_text(encoding="utf-8"))

    # --- 1. HI-Medium test_normal & test_tail ---
    print("=== [1/3] Evaluating HI-Medium v2 (full + non-ACH/Hub specialists) ===")
    norm_where = f"f.ts >= TIMESTAMP '{TEST_NORMAL_START}' AND f.ts < TIMESTAMP '{TEST_TAIL_START}'"
    tail_where = f"f.ts >= TIMESTAMP '{TEST_TAIL_START}'"
    _, Xn53, yn = load_v2_matrix(FEATURES_PARQUET_PATH, EXTRA_FEATURES_PARQUET_PATH, MODEL_FEATURES_V2, norm_where, CAT_SET)
    s_full_n = _predict_xgb(m_full, n_full, MODEL_FEATURES_V2, Xn53)
    s_na_n = _predict_xgb(m_na, n_na, MODEL_FEATURES_V2, Xn53)
    s_hb_n = _predict_xgb(m_hb, n_hb, MODEL_FEATURES_V2, Xn53)

    pay_fmt_idx = MODEL_FEATURES_V2.index("pay_fmt_id")
    s_prior_idx = MODEL_FEATURES_V2.index("sender_prior_tx")
    non_ach_mask = Xn53[:, pay_fmt_idx] != 0
    hub_mask = Xn53[:, s_prior_idx] >= 1000

    hi_full_metrics = _metrics(yn, s_full_n, thr=meta["hi_full_v2"]["val_threshold"])
    hi_full_slices = _slice_eval(s_full_n, yn, meta["hi_full_v2"]["val_threshold"], FEATURES_PARQUET_PATH, CLEAN_PARQUET_PATH, norm_where)

    # Check non-ACH & Hub specialist standalone metrics on their target slices!
    na_thr = meta["hi_non_ach_v2"]["val_threshold"]
    hb_thr = meta["hi_hub_v2"]["val_threshold"]
    na_slice_metrics = _metrics(yn[non_ach_mask], s_na_n[non_ach_mask], thr=na_thr)
    hb_slice_metrics = _metrics(yn[hub_mask], s_hb_n[hub_mask], thr=hb_thr)

    # Check per-channel non-ACH specialist recall (also at top 0.1% & 0.5% budget!).
    na_budget = _budget_metrics(yn[non_ach_mask], s_na_n[non_ach_mask], (0.1, 0.5, 1.0))
    hb_budget = _budget_metrics(yn[hub_mask], s_hb_n[hub_mask], (0.1, 0.5, 1.0))
    na_full_comp = _metrics(yn[non_ach_mask], s_full_n[non_ach_mask], thr=meta["hi_full_v2"]["val_threshold"])
    hb_full_comp = _metrics(yn[hub_mask], s_full_n[hub_mask], thr=meta["hi_full_v2"]["val_threshold"])

    # Routed multi-specialist alert mask (uses each specialist ONLY on its intended slice)
    routed_alert = (
        ((~non_ach_mask & ~hub_mask) & (s_full_n >= meta["hi_full_v2"]["val_threshold"]))
        | (non_ach_mask & (s_na_n >= na_thr))
        | (hub_mask & (s_hb_n >= hb_thr))
    )
    tp_r = int(np.count_nonzero(routed_alert & (yn == 1)))
    fp_r = int(np.count_nonzero(routed_alert & (yn == 0)))
    fn_r = int(np.count_nonzero(~routed_alert & (yn == 1)))
    prec_r = tp_r / (tp_r + fp_r) if (tp_r + fp_r) else 0.0
    rec_r = tp_r / (tp_r + fn_r) if (tp_r + fn_r) else 0.0
    f1_r = 2 * prec_r * rec_r / (prec_r + rec_r) if (prec_r + rec_r) else 0.0
    del Xn53, s_full_n, s_na_n, s_hb_n; gc.collect()

    _, Xt53, yt = load_v2_matrix(FEATURES_PARQUET_PATH, EXTRA_FEATURES_PARQUET_PATH, MODEL_FEATURES_V2, tail_where, CAT_SET)
    s_full_t = _predict_xgb(m_full, n_full, MODEL_FEATURES_V2, Xt53)
    hi_tail_metrics = _metrics(yt, s_full_t, thr=meta["hi_full_v2"]["val_threshold"])
    del Xt53, yt, s_full_t; gc.collect()

    _, Xn_u, yn_u = load_v2_matrix(FEATURES_PARQUET_PATH, EXTRA_FEATURES_PARQUET_PATH, UNIVERSAL_FEATURES_V2, norm_where)
    hi_uni_metrics = _metrics(yn_u, _predict_xgb(m_uni, n_uni, UNIVERSAL_FEATURES_V2, Xn_u), thr=meta["universal_hi_v2"]["val_threshold"])
    del Xn_u, yn_u; gc.collect()

    _, Xn_i, yn_i = load_v2_matrix(FEATURES_PARQUET_PATH, EXTRA_FEATURES_PARQUET_PATH, INVARIANT_FEATURES_V2, norm_where)
    hi_inv_metrics = _metrics(yn_i, _predict_xgb(m_inv, n_inv, INVARIANT_FEATURES_V2, Xn_i), thr=meta["universal_hi_invariant"]["val_threshold"])
    del Xn_i, yn_i; gc.collect()

    print(f"  HI-Medium Full v2 (53f): PR={hi_full_metrics['pr_auc']:.5f} ROC={hi_full_metrics['roc_auc']:.5f} F1={hi_full_metrics['f1']:.4f} P={hi_full_metrics['precision']:.4f} R={hi_full_metrics['recall']:.4f}")
    print(f"  HI-Medium Routed Alerts: F1={f1_r:.4f} P={prec_r:.4f} R={rec_r:.4f} TP={tp_r} FP={fp_r} FN={fn_r}")
    print(f"  Non-ACH slice (53f vs spec): PR {na_full_comp['pr_auc']:.5f} -> {na_slice_metrics['pr_auc']:.5f} | R {na_full_comp['recall']:.4f} -> {na_slice_metrics['recall']:.4f}")
    print(f"  Hub slice     (53f vs spec): PR {hb_full_comp['pr_auc']:.5f} -> {hb_slice_metrics['pr_auc']:.5f} | R {hb_full_comp['recall']:.4f} -> {hb_slice_metrics['recall']:.4f}")
    print(f"  HI-Medium Universal v2 (47f): PR={hi_uni_metrics['pr_auc']:.5f} F1={hi_uni_metrics['f1']:.4f}")
    print(f"  HI-Medium Invariant v2 (40f): PR={hi_inv_metrics['pr_auc']:.5f} F1={hi_inv_metrics['f1']:.4f}")

    # --- 2. SAML-D zero-shot (v2 universal, invariant, anomaly ensemble, hybrid blend) ---
    print("\n=== [2/3] Evaluating SAML-D zero-shot v2 ===")
    s_where = f"f.ts >= TIMESTAMP '{SAML_TEST_START}'"
    s_tx, s_Xu, sy = load_v2_matrix(SAML_DIR / "features.parquet", SAML_DIR / "extra_features.parquet", UNIVERSAL_FEATURES_V2, s_where)
    s_u_scores = _predict_xgb(m_uni, n_uni, UNIVERSAL_FEATURES_V2, s_Xu)
    s_ano = fit_score_unsupervised_ensemble(s_Xu, UNIVERSAL_FEATURES_V2)
    s_hyb = blend_rank_scores(s_u_scores, s_ano["scores"], supervised_weight=0.80)
    del s_Xu; gc.collect()

    _, s_Xi, sy_i = load_v2_matrix(SAML_DIR / "features.parquet", SAML_DIR / "extra_features.parquet", INVARIANT_FEATURES_V2, s_where)
    s_inv_scores = _predict_xgb(m_inv, n_inv, INVARIANT_FEATURES_V2, s_Xi)
    s_inv_hyb = blend_rank_scores(s_inv_scores, s_ano["scores"], supervised_weight=0.80)
    del s_Xi; gc.collect()

    saml_uni_hi = _metrics(sy, s_u_scores, thr=meta["universal_hi_v2"]["val_threshold"])
    saml_uni_opt = _metrics(sy, s_u_scores, thr=None)
    saml_uni_budget = _budget_metrics(sy, s_u_scores)
    saml_ano_m = _metrics(sy, s_ano["scores"], thr=None)
    saml_ano_budget = _budget_metrics(sy, s_ano["scores"])
    saml_hyb_m = _metrics(sy, s_hyb, thr=None)
    saml_hyb_budget = _budget_metrics(sy, s_hyb)
    saml_inv_m = _metrics(sy_i, s_inv_scores, thr=None)
    saml_inv_budget = _budget_metrics(sy_i, s_inv_scores)
    saml_inv_hyb_m = _metrics(sy_i, s_inv_hyb, thr=None)
    typ_uni = _saml_typology_breakdown(s_tx, s_u_scores, thr=float(np.quantile(s_u_scores, 0.99)))
    typ_hyb = _saml_typology_breakdown(s_tx, s_hyb, thr=float(np.quantile(s_hyb, 0.99)))
    typ_inv = _saml_typology_breakdown(s_tx, s_inv_scores, thr=float(np.quantile(s_inv_scores, 0.99)))

    print(f"  SAML-D universal_v2 (47f): PR={saml_uni_opt['pr_auc']:.5f} ROC={saml_uni_opt['roc_auc']:.5f} P@100={saml_uni_opt['p_at_100']:.3f} P@1000={saml_uni_opt['p_at_1000']:.3f} top0.1% P={saml_uni_budget['top_0.1pct']['precision']:.3f}")
    print(f"  SAML-D anomaly_ens (0 lbl): PR={saml_ano_m['pr_auc']:.5f} ROC={saml_ano_m['roc_auc']:.5f} P@100={saml_ano_m['p_at_100']:.3f} P@1000={saml_ano_m['p_at_1000']:.3f}")
    print(f"  SAML-D hybrid_v2 (80/20):  PR={saml_hyb_m['pr_auc']:.5f} ROC={saml_hyb_m['roc_auc']:.5f} P@100={saml_hyb_m['p_at_100']:.3f} P@1000={saml_hyb_m['p_at_1000']:.3f}")
    print(f"  SAML-D invariant (40f):    PR={saml_inv_m['pr_auc']:.5f} ROC={saml_inv_m['roc_auc']:.5f} P@100={saml_inv_m['p_at_100']:.3f} P@1000={saml_inv_m['p_at_1000']:.3f}")
    print(f"  SAML-D inv_hybrid (80/20): PR={saml_inv_hyb_m['pr_auc']:.5f} ROC={saml_inv_hyb_m['roc_auc']:.5f} P@100={saml_inv_hyb_m['p_at_100']:.3f} P@1000={saml_inv_hyb_m['p_at_1000']:.3f}")

    # --- 3. PaySim zero-shot (v2 universal, invariant, improved active-col anomaly ensemble) ---
    print("\n=== [3/3] Evaluating PaySim zero-shot v2 ===")
    p_where = f"f.ts >= TIMESTAMP '{PAYSIM_TEST_START}'"
    _, p_Xu, py = load_v2_matrix(PAYSIM_DIR / "features.parquet", PAYSIM_DIR / "extra_features.parquet", UNIVERSAL_FEATURES_V2, p_where)
    p_u_scores = _predict_xgb(m_uni, n_uni, UNIVERSAL_FEATURES_V2, p_Xu)
    p_ano = fit_score_unsupervised_ensemble(p_Xu, UNIVERSAL_FEATURES_V2)
    p_iso_only = p_ano["iso_scores"]
    p_tail_only = p_ano["tail_scores"]
    del p_Xu; gc.collect()

    _, p_Xi, py_i = load_v2_matrix(PAYSIM_DIR / "features.parquet", PAYSIM_DIR / "extra_features.parquet", INVARIANT_FEATURES_V2, p_where)
    p_inv_scores = _predict_xgb(m_inv, n_inv, INVARIANT_FEATURES_V2, p_Xi)
    del p_Xi; gc.collect()

    pay_uni_m = _metrics(py, p_u_scores, thr=None)
    pay_inv_m = _metrics(py_i, p_inv_scores, thr=None)
    pay_iso_m = _metrics(py, p_iso_only, thr=None)
    pay_tail_m = _metrics(py, p_tail_only, thr=None)
    pay_ano_m = _metrics(py, p_ano["scores"], thr=None)
    pay_ano_budget = _budget_metrics(py, p_ano["scores"])

    print(f"  PaySim universal_v2 (47f): PR={pay_uni_m['pr_auc']:.5f} ROC={pay_uni_m['roc_auc']:.5f}")
    print(f"  PaySim invariant (40f):    PR={pay_inv_m['pr_auc']:.5f} ROC={pay_inv_m['roc_auc']:.5f}")
    print(f"  PaySim active_IF (0 lbl):  PR={pay_iso_m['pr_auc']:.5f} ROC={pay_iso_m['roc_auc']:.5f} P@100={pay_iso_m['p_at_100']:.3f} P@1000={pay_iso_m['p_at_1000']:.3f}")
    print(f"  PaySim tail_zscore (0 lbl):PR={pay_tail_m['pr_auc']:.5f} ROC={pay_tail_m['roc_auc']:.5f} P@100={pay_tail_m['p_at_100']:.3f} P@1000={pay_tail_m['p_at_1000']:.3f}")
    print(f"  PaySim anomaly_ens (routed):PR={pay_ano_m['pr_auc']:.5f} ROC={pay_ano_m['roc_auc']:.5f} P@100={pay_ano_m['p_at_100']:.3f} P@1000={pay_ano_m['p_at_1000']:.3f} top0.5% R={pay_ano_budget['top_0.5pct']['recall']:.3f}")
    print(f"  PaySim dropped constant cols: {len(p_ano['dropped_constant_features'])} -> {p_ano['dropped_constant_features'][:8]}...")

    # Save model registry for router & score_external.py.
    registry = {
        "version": "2.0",
        "feature_sets": {
            "full_v2": MODEL_FEATURES_V2,
            "universal_v2": UNIVERSAL_FEATURES_V2,
            "invariant_v2": INVARIANT_FEATURES_V2,
            "schema_dependent": SCHEMA_DEPENDENT_FEATURES,
            "simulator_sensitive": SIMULATOR_SENSITIVE_FEATURES,
        },
        "models": {
            "hi_full_v2": {"path": str(V2_MODELS_DIR / "hi_full_v2.json"), "calibrator": str(V2_MODELS_DIR / "hi_full_v2_calibrator.joblib"), "features": "full_v2", **meta["hi_full_v2"]},
            "hi_non_ach_v2": {"path": str(V2_MODELS_DIR / "hi_non_ach_v2.json"), "features": "full_v2", "slice": "pay_fmt_id != 0", **meta["hi_non_ach_v2"]},
            "hi_hub_v2": {"path": str(V2_MODELS_DIR / "hi_hub_v2.json"), "features": "full_v2", "slice": "sender_prior_tx >= 1000", **meta["hi_hub_v2"]},
            "universal_hi_v2": {"path": str(V2_MODELS_DIR / "universal_hi_v2.json"), "features": "universal_v2", **meta["universal_hi_v2"]},
            "universal_hi_invariant": {"path": str(V2_MODELS_DIR / "universal_hi_invariant.json"), "features": "invariant_v2", **meta["universal_hi_invariant"]},
        },
        "reference_stats": str(HI_TRAIN_STATS_JSON),
    }
    MODEL_REGISTRY_JSON.write_text(json.dumps(registry, indent=2), encoding="utf-8")

    v1_xgb = next(m for m in v1_summary["models"] if m["model"] == "xgboost_gbdt")
    report = {
        "routing_decisions": routing,
        "v1_baselines": {
            "hi_medium_42f_test_normal": {
                "pr_auc": round(v1_xgb["test_normal"]["pr_auc"], 5),
                "roc_auc": round(v1_xgb["test_normal"]["roc_auc"], 5),
                "precision": round(v1_xgb["test_normal"]["precision"], 4),
                "recall": round(v1_xgb["test_normal"]["recall"], 4),
                "f1": round(v1_xgb["test_normal"]["f1"], 4),
            },
            "saml_d_zs_42f_pr_auc": v1_ext["experiments"]["A_zeroshot_hi42"]["saml_d_at_hi_threshold"]["pr_auc"],
            "saml_d_zs_u36_pr_auc": v1_ext["experiments"]["C_universal36_trained_hi_only"]["saml_d_zeroshot"]["pr_auc"],
            "paysim_zs_42f_pr_auc": v1_ext["experiments"]["A_zeroshot_hi42"]["paysim_at_hi_threshold"]["pr_auc"],
            "paysim_iso_v1": v1_ext["experiments"]["B_unsupervised_isolation_forest"]["paysim"],
        },
        "hi_medium_v2": {
            "full_53f_normal": hi_full_metrics,
            "full_53f_tail": hi_tail_metrics,
            "full_53f_slices": hi_full_slices,
            "routed_with_specialists": {"precision": round(prec_r, 4), "recall": round(rec_r, 4), "f1": round(f1_r, 4), "tp": tp_r, "fp": fp_r, "fn": fn_r, "alerts": tp_r + fp_r},
            "non_ach_comparison": {"full_53f": na_full_comp, "specialist": na_slice_metrics, "specialist_budgets": na_budget},
            "hub_comparison": {"full_53f": hb_full_comp, "specialist": hb_slice_metrics, "specialist_budgets": hb_budget},
            "universal_47f_normal": hi_uni_metrics,
            "invariant_40f_normal": hi_inv_metrics,
        },
        "saml_d_v2": {
            "universal_47f_at_hi_thr": saml_uni_hi,
            "universal_47f_oracle": saml_uni_opt,
            "universal_47f_budgets": saml_uni_budget,
            "anomaly_ensemble": saml_ano_m,
            "anomaly_budgets": saml_ano_budget,
            "hybrid_80_20": saml_hyb_m,
            "hybrid_budgets": saml_hyb_budget,
            "invariant_40f_oracle": saml_inv_m,
            "invariant_budgets": saml_inv_budget,
            "invariant_hybrid_80_20": saml_inv_hyb_m,
            "typology_top1pct_universal_v2": typ_uni,
            "typology_top1pct_hybrid_v2": typ_hyb,
            "typology_top1pct_invariant_v2": typ_inv,
        },
        "paysim_v2": {
            "universal_47f": pay_uni_m,
            "invariant_40f": pay_inv_m,
            "active_iso_only": pay_iso_m,
            "tail_zscore_only": pay_tail_m,
            "anomaly_ensemble_routed": pay_ano_m,
            "anomaly_budgets": pay_ano_budget,
            "dropped_constant_features": p_ano["dropped_constant_features"],
            "active_features": p_ano["active_features"],
        },
        "feature_importances": {k: v.get("top_features", []) for k, v in meta.items()},
        "eval_seconds": round(perf_counter() - t0, 1),
    }
    V2_REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {V2_REPORT_JSON} and {MODEL_REGISTRY_JSON} ({report['eval_seconds']}s)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", choices=["stats", "primary", "specialists", "universal", "invariant", "eval", "all"], required=True)
    args = parser.parse_args()
    if args.step in ("stats", "all"):
        step_stats()
    if args.step in ("primary", "all"):
        step_primary()
    if args.step in ("specialists", "all"):
        step_specialists()
    if args.step in ("universal", "all"):
        step_universal()
    if args.step in ("invariant", "all"):
        step_invariant()
    if args.step in ("eval", "all"):
        step_eval()


if __name__ == "__main__":
    main()
