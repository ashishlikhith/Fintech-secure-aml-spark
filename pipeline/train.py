"""Resumable full-data training, calibration, evaluation, SHAP, and DuckDB export."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from pipeline.config import (
    ACCOUNTS_PARQUET_PATH,
    CATEGORICAL_FEATURES,
    CLEAN_PARQUET_PATH,
    CURRENCIES,
    CURVES_JSON,
    DUCKDB_PATH,
    EVAL_SUMMARY_JSON,
    FEATURE_LABELS,
    FEATURE_SCHEMA_JSON,
    FEATURES_PARQUET_PATH,
    MODELS_DIR,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    PAYMENT_FORMATS,
    SHAP_GLOBAL_JSON,
    SLICES_JSON,
    TEST_ALERTS_PARQUET,
    TEST_NORMAL_START,
    TEST_TAIL_START,
    VAL_START,
    ensure_dirs,
)
from pipeline.ingest import connect_duckdb

TIMINGS_PATH = MODELS_DIR / "_timings.json"
MODEL_ORDER = [
    "rule_ach_cross_bank",
    "logistic_regression",
    "lightgbm_rf",
    "xgboost_gbdt",
    "lightgbm_gbdt",
]


def _save_timing(name: str, seconds: float, meta: dict[str, Any] | None = None) -> None:
    data = json.loads(TIMINGS_PATH.read_text(encoding="utf-8")) if TIMINGS_PATH.is_file() else {}
    data[name] = {"seconds": round(seconds, 2), **(meta or {})}
    TIMINGS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _load_timings() -> dict[str, Any]:
    return json.loads(TIMINGS_PATH.read_text(encoding="utf-8")) if TIMINGS_PATH.is_file() else {}


def _load_split(features_parquet: Path, where_sql: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load one chronological split from Parquet into float32/int8 arrays."""
    con = connect_duckdb()
    feat_sql = ", ".join(MODEL_FEATURES)
    tbl = con.execute(
        f"""
        SELECT tx_id, label, {feat_sql}
        FROM '{features_parquet}'
        WHERE {where_sql}
        ORDER BY tx_id
        """
    ).to_arrow_table()
    con.close()

    tx_ids = tbl["tx_id"].to_numpy()
    labels = tbl["label"].to_numpy().astype(np.int8)
    X = np.empty((len(labels), len(MODEL_FEATURES)), dtype=np.float32)
    for idx, col in enumerate(MODEL_FEATURES):
        arr = tbl[col].to_numpy().astype(np.float32, copy=False)
        if col in CATEGORICAL_FEATURES:
            arr = np.where(arr < 0, np.nan, arr)
        X[:, idx] = arr
    return tx_ids, X, labels


def _rule_score(X: np.ndarray) -> np.ndarray:
    """Transparent AML heuristic baseline: ACH + cross-bank, excluding self-transfers."""
    pay_fmt = X[:, MODEL_FEATURES.index("pay_fmt_id")]
    cross_bank = X[:, MODEL_FEATURES.index("is_cross_bank")]
    self_tx = X[:, MODEL_FEATURES.index("is_self_transfer")]
    return np.where(
        (pay_fmt == 0) & (cross_bank == 1) & (self_tx == 0),
        1.0,
        np.where(pay_fmt == 0, 0.4, 0.0),
    ).astype(np.float32)


def _signed_log_scale(X: np.ndarray, means: np.ndarray, stds: np.ndarray) -> np.ndarray:
    """Signed log1p + z-score + one-hot encoding for linear model chunks."""
    n_cat = len(CATEGORICAL_FEATURES)
    num = np.nan_to_num(X[:, n_cat:].astype(np.float32, copy=True), nan=0.0, posinf=1e15, neginf=-1e15)
    num = np.sign(num) * np.log1p(np.abs(num))
    scaled = np.clip((num - means) / stds, -10.0, 10.0).astype(np.float32)
    cat_sizes = [len(PAYMENT_FORMATS), len(CURRENCIES), len(CURRENCIES)]
    total_cat = sum(cat_sizes)
    out = np.zeros((X.shape[0], total_cat + scaled.shape[1]), dtype=np.float32)
    offset = 0
    for j, size in enumerate(cat_sizes):
        vals = X[:, j]
        valid = (~np.isnan(vals)) & (vals >= 0) & (vals < size)
        out[np.flatnonzero(valid), offset + vals[valid].astype(np.int32)] = 1.0
        offset += size
    out[:, total_cat:] = scaled
    return out


def _best_f1_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Return (threshold, best_f1) maximizing F1 while keeping tied scores together."""
    pos_total = int(np.count_nonzero(labels == 1))
    if pos_total == 0 or labels.size == 0:
        return 0.5, 0.0
    order = np.argsort(-scores, kind="mergesort")
    s_scores = scores[order]
    s_labels = labels[order]
    cum_tp = np.cumsum(s_labels == 1, dtype=np.int64)
    ends = np.r_[np.flatnonzero(s_scores[:-1] != s_scores[1:]), len(s_scores) - 1]
    tp = cum_tp[ends]
    fp = ends + 1 - tp
    fn = pos_total - tp
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp, dtype=np.float64), where=denom > 0)
    best = int(np.argmax(f1))
    return float(s_scores[ends[best]]), float(f1[best])


def _confusion_at(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    pred = scores >= threshold
    pos = labels == 1
    tp = int(np.count_nonzero(pred & pos))
    fp = int(np.count_nonzero(pred & ~pos))
    fn = int(np.count_nonzero(~pred & pos))
    tn = int(labels.size - tp - fp - fn)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (tp + tn) / labels.size if labels.size else 0.0
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "alerts": tp + fp,
        "alert_rate": float((tp + fp) / labels.size) if labels.size else 0.0,
    }


def _precision_recall_at_k(labels: np.ndarray, scores: np.ndarray, ks: tuple[int, ...]) -> dict[str, dict[str, float]]:
    pos_total = int(np.count_nonzero(labels == 1))
    order = np.argsort(-scores, kind="mergesort")
    sorted_labels = labels[order]
    out: dict[str, dict[str, float]] = {}
    for k in ks:
        kk = min(k, len(sorted_labels))
        if kk == 0:
            continue
        hits = int(np.count_nonzero(sorted_labels[:kk] == 1))
        out[str(k)] = {
            "k": kk,
            "tp": hits,
            "precision": float(hits / kk),
            "recall": float(hits / pos_total) if pos_total else 0.0,
        }
    return out


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 260) -> list[list[float]]:
    if len(x) <= max_points:
        return [[round(float(a), 6), round(float(b), 6)] for a, b in zip(x, y)]
    idx = np.unique(np.linspace(0, len(x) - 1, max_points).astype(int))
    return [[round(float(x[i]), 6), round(float(y[i]), 6)] for i in idx]


def _threshold_sweep(labels: np.ndarray, raw_scores: np.ndarray, cal_probs: np.ndarray, days: float) -> list[dict[str, Any]]:
    q_grid = np.unique(np.r_[np.geomspace(1e-5, 0.25, 40), np.linspace(0.25, 0.999, 25)])
    raw_thresholds = np.unique(np.quantile(raw_scores, np.clip(1.0 - q_grid, 0.0, 1.0)))
    points = []
    for thr in np.sort(raw_thresholds):
        m = _confusion_at(labels, raw_scores, float(thr))
        mask = raw_scores >= thr
        min_cal = float(cal_probs[mask].min()) if np.any(mask) else 1.0
        points.append(
            {
                "raw_threshold": round(float(thr), 6),
                "calibrated_threshold": round(min_cal, 6),
                "alerts": m["alerts"],
                "alerts_per_day": round(m["alerts"] / max(days, 1.0), 1),
                "tp": m["tp"],
                "fp": m["fp"],
                "fn": m["fn"],
                "precision": round(m["precision"], 5),
                "recall": round(m["recall"], 5),
                "f1": round(m["f1"], 5),
            }
        )
    return points


def step_baselines() -> None:
    """Train unweighted Logistic Regression and LightGBM-RF on all 21.15M train rows."""
    ensure_dirs()
    _, X_train, y_train = _load_split(FEATURES_PARQUET_PATH, f"ts < TIMESTAMP '{VAL_START}'")
    _, X_val, y_val = _load_split(
        FEATURES_PARQUET_PATH, f"ts >= TIMESTAMP '{VAL_START}' AND ts < TIMESTAMP '{TEST_NORMAL_START}'"
    )
    n_train = len(y_train)
    n_cat = len(CATEGORICAL_FEATURES)
    cat_indices = list(range(n_cat))

    t0 = perf_counter()
    _ = _rule_score(X_val)
    _save_timing("rule_ach_cross_bank", perf_counter() - t0)
    print(f"[baseline 1/3] rule_ach_cross_bank done.")

    # Unweighted logistic regression keeps probabilities well-calibrated at 0.1% prior.
    t0 = perf_counter()
    batch = 500_000
    num_sum = np.zeros(len(NUMERIC_FEATURES), dtype=np.float64)
    num_sq = np.zeros(len(NUMERIC_FEATURES), dtype=np.float64)
    for start in range(0, n_train, batch):
        chunk = np.nan_to_num(X_train[start : start + batch, n_cat:], nan=0.0, posinf=1e15, neginf=-1e15)
        chunk = np.sign(chunk) * np.log1p(np.abs(chunk))
        num_sum += chunk.sum(axis=0, dtype=np.float64)
        num_sq += np.square(chunk, dtype=np.float64).sum(axis=0, dtype=np.float64)
    means = (num_sum / n_train).astype(np.float32)
    vars_ = np.maximum(num_sq / n_train - np.square(means.astype(np.float64)), 0.0)
    stds = np.where(np.sqrt(vars_) < 1e-6, 1.0, np.sqrt(vars_)).astype(np.float32)

    sgd = SGDClassifier(loss="log_loss", penalty="l2", alpha=1e-5, learning_rate="optimal", random_state=42)
    classes = np.array([0, 1], dtype=np.int8)
    for start in range(0, n_train, batch):
        Xb = _signed_log_scale(X_train[start : start + batch], means, stds)
        sgd.partial_fit(Xb, y_train[start : start + batch], classes=classes)
    val_lr = np.concatenate(
        [sgd.predict_proba(_signed_log_scale(X_val[s : s + batch], means, stds))[:, 1] for s in range(0, len(y_val), batch)]
    )
    joblib.dump({"model": sgd, "means": means, "stds": stds}, MODELS_DIR / "logistic_regression.joblib")
    ap_lr = float(average_precision_score(y_val, val_lr))
    roc_lr = float(roc_auc_score(y_val, val_lr))
    _save_timing("logistic_regression", perf_counter() - t0, {"val_pr_auc": round(ap_lr, 5)})
    print(f"[baseline 2/3] logistic_regression (unweighted): val PR-AUC={ap_lr:.5f}, ROC={roc_lr:.5f} ({perf_counter() - t0:.1f}s)")

    # LightGBM Random Forest mode (unweighted, 100 trees on full 21.15M rows).
    t0 = perf_counter()
    dtrain = lgb.Dataset(X_train, label=y_train, feature_name=MODEL_FEATURES, categorical_feature=cat_indices)
    rf_params = {
        "objective": "binary",
        "boosting_type": "rf",
        "num_leaves": 63,
        "min_child_samples": 100,
        "feature_fraction": 0.7,
        "bagging_fraction": 0.7,
        "bagging_freq": 1,
        "n_jobs": 4,
        "seed": 42,
        "verbose": -1,
    }
    lgb_rf = lgb.train(rf_params, dtrain, num_boost_round=100)
    lgb_rf.save_model(str(MODELS_DIR / "lightgbm_rf.txt"))
    val_rf = lgb_rf.predict(X_val)
    ap_rf = float(average_precision_score(y_val, val_rf))
    roc_rf = float(roc_auc_score(y_val, val_rf))
    _save_timing("lightgbm_rf", perf_counter() - t0, {"val_pr_auc": round(ap_rf, 5)})
    print(f"[baseline 3/3] lightgbm_rf (unweighted, 100 trees): val PR-AUC={ap_rf:.5f}, ROC={roc_rf:.5f} ({perf_counter() - t0:.1f}s)")


def step_lightgbm() -> None:
    """Train unweighted LightGBM GBDT (naturally calibrated, avoids SPW=1070 explosion)."""
    ensure_dirs()
    _, X_train, y_train = _load_split(FEATURES_PARQUET_PATH, f"ts < TIMESTAMP '{VAL_START}'")
    _, X_val, y_val = _load_split(
        FEATURES_PARQUET_PATH, f"ts >= TIMESTAMP '{VAL_START}' AND ts < TIMESTAMP '{TEST_NORMAL_START}'"
    )
    cat_indices = list(range(len(CATEGORICAL_FEATURES)))
    t0 = perf_counter()
    dtrain = lgb.Dataset(X_train, label=y_train, feature_name=MODEL_FEATURES, categorical_feature=cat_indices)
    dval = lgb.Dataset(X_val, label=y_val, reference=dtrain, feature_name=MODEL_FEATURES, categorical_feature=cat_indices)
    lgb_params = {
        "objective": "binary",
        "metric": ["binary_logloss", "average_precision"],
        "boosting_type": "gbdt",
        "learning_rate": 0.08,
        "num_leaves": 63,
        "min_child_samples": 100,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 2.0,
        "max_bin": 255,
        "n_jobs": 4,
        "seed": 42,
        "verbose": -1,
    }
    booster = lgb.train(
        lgb_params,
        dtrain,
        num_boost_round=220,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(25, first_metric_only=True, verbose=False), lgb.log_evaluation(40)],
    )
    booster.save_model(str(MODELS_DIR / "lightgbm_gbdt.txt"), num_iteration=booster.best_iteration)
    val_p = booster.predict(X_val, num_iteration=booster.best_iteration)
    ap = float(average_precision_score(y_val, val_p))
    roc = float(roc_auc_score(y_val, val_p))
    _save_timing("lightgbm_gbdt", perf_counter() - t0, {"best_iteration": int(booster.best_iteration), "val_pr_auc": round(ap, 5)})
    print(f"lightgbm_gbdt best_iter={booster.best_iteration}: val PR-AUC={ap:.5f}, ROC={roc:.5f} ({perf_counter() - t0:.1f}s)")


def step_xgboost() -> None:
    """Train unweighted XGBoost hist GBDT on all 21.15M train rows."""
    ensure_dirs()
    _, X_train, y_train = _load_split(FEATURES_PARQUET_PATH, f"ts < TIMESTAMP '{VAL_START}'")
    _, X_val, y_val = _load_split(
        FEATURES_PARQUET_PATH, f"ts >= TIMESTAMP '{VAL_START}' AND ts < TIMESTAMP '{TEST_NORMAL_START}'"
    )
    feat_types = ["c" if c in CATEGORICAL_FEATURES else "q" for c in MODEL_FEATURES]
    t0 = perf_counter()
    dtrain_x = xgb.DMatrix(X_train, label=y_train, feature_names=MODEL_FEATURES, feature_types=feat_types, enable_categorical=True)
    dval_x = xgb.DMatrix(X_val, label=y_val, feature_names=MODEL_FEATURES, feature_types=feat_types, enable_categorical=True)
    xgb_params = {
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "tree_method": "hist",
        "max_bin": 128,
        "max_depth": 6,
        "learning_rate": 0.10,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 10.0,
        "reg_lambda": 2.0,
        "nthread": 4,
        "seed": 42,
    }
    xgb_model = xgb.train(
        xgb_params,
        dtrain_x,
        num_boost_round=100,
        evals=[(dval_x, "val")],
        early_stopping_rounds=20,
        verbose_eval=20,
    )
    best_ntree = xgb_model.best_iteration + 1
    xgb_model.save_model(str(MODELS_DIR / "xgboost_gbdt.json"))
    val_p = xgb_model.predict(dval_x, iteration_range=(0, best_ntree))
    ap = float(average_precision_score(y_val, val_p))
    roc = float(roc_auc_score(y_val, val_p))
    _save_timing("xgboost_gbdt", perf_counter() - t0, {"best_iteration": int(best_ntree), "val_pr_auc": round(ap, 5)})
    print(f"xgboost_gbdt best_iter={best_ntree}: val PR-AUC={ap:.5f}, ROC={roc:.5f} ({perf_counter() - t0:.1f}s)")


def _compute_slices(scores_normal: np.ndarray, labels_normal: np.ndarray, threshold: float) -> dict[str, list[dict[str, Any]]]:
    con = connect_duckdb()
    tbl = con.execute(
        f"""
        SELECT
            t.pay_fmt,
            t.pay_curr,
            f.is_cross_bank,
            f.is_self_transfer,
            CASE WHEN f.sender_prior_tx >= 1000 THEN 'Hub account (>=1k prior tx)' ELSE 'Regular account (<1k prior tx)' END AS account_type,
            CASE
                WHEN f.amt_usd < 100 THEN '<$100'
                WHEN f.amt_usd < 1000 THEN '$100–$1k'
                WHEN f.amt_usd < 9000 THEN '$1k–$9k'
                WHEN f.amt_usd < 10000 THEN '$9k–$10k'
                WHEN f.amt_usd < 50000 THEN '$10k–$50k'
                WHEN f.amt_usd < 1000000 THEN '$50k–$1M'
                ELSE '>=$1M'
            END AS amount_bucket
        FROM '{FEATURES_PARQUET_PATH}' f
        JOIN '{CLEAN_PARQUET_PATH}' t ON f.tx_id = t.tx_id
        WHERE f.ts >= TIMESTAMP '{TEST_NORMAL_START}' AND f.ts < TIMESTAMP '{TEST_TAIL_START}'
        ORDER BY f.tx_id
        """
    ).to_arrow_table()
    con.close()

    slices: dict[str, list[dict[str, Any]]] = {}
    for col in ("pay_fmt", "pay_curr", "is_cross_bank", "is_self_transfer", "account_type", "amount_bucket"):
        vals = tbl[col].to_numpy()
        rows = []
        for v in pd.unique(vals):
            mask = vals == v
            y = labels_normal[mask]
            s = scores_normal[mask]
            pos = int(np.count_nonzero(y == 1))
            m = _confusion_at(y, s, threshold)
            ap = float(average_precision_score(y, s)) if 0 < pos < len(y) else None
            rows.append(
                {
                    "slice": str(v),
                    "rows": int(len(y)),
                    "positives": pos,
                    "rate": float(pos / len(y)) if len(y) else 0.0,
                    "pr_auc": round(ap, 5) if ap is not None else None,
                    "precision": round(m["precision"], 5),
                    "recall": round(m["recall"], 5),
                    "f1": round(m["f1"], 5),
                    "tp": m["tp"],
                    "fp": m["fp"],
                    "fn": m["fn"],
                }
            )
        rows.sort(key=lambda r: (-r["positives"], -r["rows"]))
        slices[col] = rows
    return slices


def _top_reasons_from_shap(contrib_row: np.ndarray, feat_row: np.ndarray, top_k: int = 5) -> list[dict[str, Any]]:
    vals = contrib_row[:-1]
    order = np.argsort(-np.abs(vals))[:top_k]
    reasons = []
    for idx in order:
        name = MODEL_FEATURES[idx]
        raw_val = feat_row[idx]
        if name == "pay_fmt_id" and not np.isnan(raw_val) and 0 <= int(raw_val) < len(PAYMENT_FORMATS):
            display_val = PAYMENT_FORMATS[int(raw_val)]
        elif name in ("pay_curr_id", "recv_curr_id") and not np.isnan(raw_val) and 0 <= int(raw_val) < len(CURRENCIES):
            display_val = CURRENCIES[int(raw_val)]
        else:
            display_val = None if np.isnan(raw_val) else round(float(raw_val), 3)
        reasons.append({"feature": name, "label": FEATURE_LABELS.get(name, name), "value": display_val, "shap": round(float(vals[idx]), 4)})
    return reasons


def _export_duckdb_views() -> None:
    if DUCKDB_PATH.exists():
        DUCKDB_PATH.unlink()
    con = connect_duckdb(str(DUCKDB_PATH))
    con.execute(f"CREATE VIEW transactions AS SELECT * FROM '{CLEAN_PARQUET_PATH}'")
    con.execute(f"CREATE VIEW accounts AS SELECT * FROM '{ACCOUNTS_PARQUET_PATH}'")
    con.execute(f"CREATE VIEW features AS SELECT * FROM '{FEATURES_PARQUET_PATH}'")
    con.execute(f"CREATE VIEW test_alerts AS SELECT * FROM '{TEST_ALERTS_PARQUET}'")
    con.execute(
        """
        CREATE TABLE daily_stats AS
        SELECT CAST(ts AS DATE) AS tx_date, count(*) AS tx_count,
               sum(label) AS positives, avg(label) AS rate, sum(amt_usd) AS volume_usd
        FROM transactions GROUP BY 1 ORDER BY 1
        """
    )
    con.execute(
        """
        CREATE TABLE format_stats AS
        SELECT pay_fmt, count(*) AS tx_count, sum(label) AS positives,
               avg(label) AS rate, count(*) FILTER (WHERE sender_id = receiver_id) AS self_transfers,
               sum(amt_usd) AS volume_usd
        FROM transactions GROUP BY 1 ORDER BY 3 DESC
        """
    )
    con.execute(
        """
        CREATE TABLE currency_stats AS
        SELECT pay_curr, count(*) AS tx_count, sum(label) AS positives,
               avg(label) AS rate, sum(amt_usd) AS volume_usd
        FROM transactions GROUP BY 1 ORDER BY 2 DESC
        """
    )
    con.execute(
        """
        CREATE TABLE top_hubs AS
        SELECT a.account_key, count(*) AS tx_count, sum(t.label) AS positives,
               avg(t.label) AS rate, count(*) FILTER (WHERE t.pay_fmt = 'ACH') AS ach_count,
               sum(t.amt_usd) AS volume_usd
        FROM transactions t JOIN accounts a ON t.sender_id = a.account_id
        GROUP BY 1 ORDER BY 2 DESC LIMIT 100
        """
    )
    con.close()
    print(f"Built persistent DuckDB database: {DUCKDB_PATH}")


def step_eval(top_alerts_normal: int = 25000, top_alerts_tail: int = 5000) -> dict[str, Any]:
    """Score val/test_normal/test_tail with all 5 saved models, calibrate, SHAP, export DB."""
    ensure_dirs()
    started = perf_counter()
    timings = _load_timings()
    feat_types = ["c" if c in CATEGORICAL_FEATURES else "q" for c in MODEL_FEATURES]

    lr_bundle = joblib.load(MODELS_DIR / "logistic_regression.joblib")
    lgb_rf = lgb.Booster(model_file=str(MODELS_DIR / "lightgbm_rf.txt"))
    lgb_gbdt = lgb.Booster(model_file=str(MODELS_DIR / "lightgbm_gbdt.txt"))
    xgb_model = xgb.Booster()
    xgb_model.load_model(str(MODELS_DIR / "xgboost_gbdt.json"))
    xgb_ntree = int(timings.get("xgboost_gbdt", {}).get("best_iteration", xgb_model.best_iteration + 1))

    batch = 500_000

    def score_all(X: np.ndarray) -> dict[str, np.ndarray]:
        dmat = xgb.DMatrix(X, feature_names=MODEL_FEATURES, feature_types=feat_types, enable_categorical=True)
        return {
            "rule_ach_cross_bank": _rule_score(X),
            "logistic_regression": np.concatenate(
                [lr_bundle["model"].predict_proba(_signed_log_scale(X[s : s + batch], lr_bundle["means"], lr_bundle["stds"]))[:, 1] for s in range(0, len(X), batch)]
            ).astype(np.float32),
            "lightgbm_rf": lgb_rf.predict(X).astype(np.float32),
            "xgboost_gbdt": xgb_model.predict(dmat, iteration_range=(0, xgb_ntree)).astype(np.float32),
            "lightgbm_gbdt": lgb_gbdt.predict(X).astype(np.float32),
        }

    print("Loading splits for evaluation...")
    _, X_val, y_val = _load_split(FEATURES_PARQUET_PATH, f"ts >= TIMESTAMP '{VAL_START}' AND ts < TIMESTAMP '{TEST_NORMAL_START}'")
    val_preds = score_all(X_val)
    del X_val
    gc.collect()

    tx_norm, X_norm, y_norm = _load_split(FEATURES_PARQUET_PATH, f"ts >= TIMESTAMP '{TEST_NORMAL_START}' AND ts < TIMESTAMP '{TEST_TAIL_START}'")
    norm_preds = score_all(X_norm)

    tx_tail, X_tail, y_tail = _load_split(FEATURES_PARQUET_PATH, f"ts >= TIMESTAMP '{TEST_TAIL_START}'")
    tail_preds = score_all(X_tail)

    # Read exact train count from DuckDB without loading X_train.
    con = connect_duckdb()
    n_train, pos_train = con.execute(
        f"SELECT count(*), sum(label) FROM '{FEATURES_PARQUET_PATH}' WHERE ts < TIMESTAMP '{VAL_START}'"
    ).fetchone()
    con.close()

    summaries = []
    curves_out: dict[str, Any] = {}
    cal_norm_map: dict[str, np.ndarray] = {}
    cal_tail_map: dict[str, np.ndarray] = {}

    for m_name in MODEL_ORDER:
        cal = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        cal.fit(val_preds[m_name].astype(np.float64), y_val.astype(np.float64))
        joblib.dump(cal, MODELS_DIR / f"{m_name}_calibrator.joblib")

        val_thr, val_f1 = _best_f1_threshold(y_val, val_preds[m_name])
        cal_norm = cal.predict(norm_preds[m_name].astype(np.float64))
        cal_tail = cal.predict(tail_preds[m_name].astype(np.float64))
        cal_norm_map[m_name] = cal_norm
        cal_tail_map[m_name] = cal_tail

        def pack(labels: np.ndarray, raw: np.ndarray, c_arr: np.ndarray, ks: tuple[int, ...]) -> dict[str, Any]:
            prev = float(np.mean(labels))
            ap = float(average_precision_score(labels, raw))
            roc = float(roc_auc_score(labels, raw))
            cm = _confusion_at(labels, raw, val_thr)
            return {
                "rows": int(labels.size),
                "positives": int(np.count_nonzero(labels == 1)),
                "prevalence": prev,
                "pr_auc": ap,
                "pr_auc_lift": float(ap / prev) if prev > 0 else 0.0,
                "roc_auc": roc,
                "brier_raw": float(brier_score_loss(labels, np.clip(raw, 0.0, 1.0))),
                "brier_calibrated": float(brier_score_loss(labels, np.clip(c_arr, 0.0, 1.0))),
                "precision_recall_at_k": _precision_recall_at_k(labels, raw, ks),
                **cm,
            }

        tn = pack(y_norm, norm_preds[m_name], cal_norm, (100, 500, 1000, 5000, 10000))
        tt = pack(y_tail, tail_preds[m_name], cal_tail, (100, 500, 1000, 2000))

        prec, rec, _ = precision_recall_curve(y_norm, norm_preds[m_name])
        fpr, tpr, _ = roc_curve(y_norm, norm_preds[m_name])
        bins = np.linspace(0.0, 1.0, 11)
        cal_pts = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (cal_norm >= lo) & (cal_norm < hi if hi < 1.0 else cal_norm <= hi)
            if np.any(mask):
                cal_pts.append({"bin_center": round(float((lo + hi) / 2), 3), "mean_pred": round(float(np.mean(cal_norm[mask])), 5), "frac_pos": round(float(np.mean(y_norm[mask])), 5), "count": int(np.count_nonzero(mask))})

        summ = {
            "model": m_name,
            "training_seconds": float(timings.get(m_name, {}).get("seconds", 0.0)),
            "val_selected_threshold": round(val_thr, 6),
            "val_best_f1": round(val_f1, 5),
            "val_pr_auc": float(average_precision_score(y_val, val_preds[m_name])),
            "test_normal": tn,
            "test_tail": tt,
        }
        summaries.append(summ)
        curves_out[m_name] = {
            "pr_curve": _downsample_curve(rec[::-1], prec[::-1], 260),
            "roc_curve": _downsample_curve(fpr, tpr, 260),
            "calibration": cal_pts,
            "threshold_sweep": _threshold_sweep(y_norm, norm_preds[m_name], cal_norm, days=3.0),
        }
        print(
            f"  {m_name:<22} | Norm PR-AUC={tn['pr_auc']:.4f} ({tn['pr_auc_lift']:.1f}x) "
            f"ROC={tn['roc_auc']:.4f} F1={tn['f1']:.4f} P={tn['precision']:.4f} R={tn['recall']:.4f} "
            f"P@1000={tn['precision_recall_at_k']['1000']['precision']:.4f} "
            f"Brier(raw/cal)={tn['brier_raw']:.5f}/{tn['brier_calibrated']:.5f} | Tail PR-AUC={tt['pr_auc']:.4f}"
        )

    best_summary = max(
        (s for s in summaries if s["model"] != "rule_ach_cross_bank"),
        key=lambda s: s["test_normal"]["pr_auc"],
    )
    best_name = best_summary["model"]
    print(f"Best model (normal-traffic PR-AUC): {best_name}")

    slices = _compute_slices(norm_preds[best_name], y_norm, best_summary["val_selected_threshold"])
    SLICES_JSON.write_text(json.dumps({"model": best_name, "slices": slices}, indent=2), encoding="utf-8")

    # TreeSHAP via LightGBM or XGBoost native C++ pred_contribs.
    print("Computing exact TreeSHAP global importance & top alert explanations...")
    pos_idx = np.flatnonzero(y_norm == 1)
    neg_idx = np.flatnonzero(y_norm == 0)
    rng = np.random.default_rng(42)
    sample_neg = rng.choice(neg_idx, size=min(40_000, len(neg_idx)), replace=False)
    shap_idx = np.sort(np.r_[pos_idx, sample_neg])

    if best_name == "xgboost_gbdt":
        dshap = xgb.DMatrix(X_norm[shap_idx], feature_names=MODEL_FEATURES, feature_types=feat_types, enable_categorical=True)
        contribs_sample = xgb_model.predict(dshap, pred_contribs=True, iteration_range=(0, xgb_ntree))
        gain_map = xgb_model.get_score(importance_type="gain")
        gain_arr = np.array([gain_map.get(f, 0.0) for f in MODEL_FEATURES], dtype=np.float64)

        def explain_rows(X_sel: np.ndarray) -> np.ndarray:
            ds = xgb.DMatrix(X_sel, feature_names=MODEL_FEATURES, feature_types=feat_types, enable_categorical=True)
            return xgb_model.predict(ds, pred_contribs=True, iteration_range=(0, xgb_ntree))
    else:
        contribs_sample = lgb_gbdt.predict(X_norm[shap_idx], pred_contrib=True)
        gain_arr = lgb_gbdt.feature_importance(importance_type="gain").astype(np.float64)

        def explain_rows(X_sel: np.ndarray) -> np.ndarray:
            return lgb_gbdt.predict(X_sel, pred_contrib=True)

    mean_abs_shap = np.mean(np.abs(contribs_sample[:, :-1]), axis=0)
    gain_total = float(gain_arr.sum()) or 1.0
    shap_global = sorted(
        [
            {"feature": f, "label": FEATURE_LABELS.get(f, f), "mean_abs_shap": round(float(mean_abs_shap[i]), 5), "gain_share": round(float(gain_arr[i] / gain_total), 5)}
            for i, f in enumerate(MODEL_FEATURES)
        ],
        key=lambda r: -r["mean_abs_shap"],
    )
    SHAP_GLOBAL_JSON.write_text(
        json.dumps({"model": best_name, "sample_rows": int(len(shap_idx)), "sample_positives": int(len(pos_idx)), "sample_negatives": int(len(sample_neg)), "features": shap_global}, indent=2),
        encoding="utf-8",
    )

    def build_alerts_df(tx_ids: np.ndarray, X: np.ndarray, y: np.ndarray, raw: np.ndarray, cal: np.ndarray, top_n: int, split_label: str) -> pd.DataFrame:
        order = np.argsort(-raw, kind="mergesort")[: min(top_n, len(raw))]
        sel_X = X[order]
        contribs = explain_rows(sel_X)
        reasons = [json.dumps(_top_reasons_from_shap(contribs[i], sel_X[i], top_k=5)) for i in range(len(order))]
        c_probs = cal[order]
        risk_band = np.where(c_probs >= 0.50, "critical", np.where(c_probs >= 0.20, "high", np.where(c_probs >= 0.05, "medium", "low")))
        return pd.DataFrame({"tx_id": tx_ids[order].astype(np.int64), "split": split_label, "label": y[order].astype(np.int8), "raw_score": raw[order].astype(np.float32), "calibrated_prob": c_probs.astype(np.float32), "risk_band": risk_band, "top_reasons_json": reasons})

    alerts_df = pd.concat(
        [
            build_alerts_df(tx_norm, X_norm, y_norm, norm_preds[best_name], cal_norm_map[best_name], top_alerts_normal, "test_normal"),
            build_alerts_df(tx_tail, X_tail, y_tail, tail_preds[best_name], cal_tail_map[best_name], top_alerts_tail, "test_tail"),
        ],
        ignore_index=True,
    )
    con = connect_duckdb()
    con.register("alerts_stage", alerts_df)
    con.execute(
        f"""
        COPY (
            SELECT
                a.tx_id, t.ts, a.split,
                s.account_key AS sender_key, r.account_key AS receiver_key,
                t.from_bank, t.to_bank, t.amt_paid, t.amt_usd,
                t.pay_curr, t.recv_curr, t.pay_fmt,
                a.label, a.raw_score, a.calibrated_prob, a.risk_band, a.top_reasons_json
            FROM alerts_stage a
            JOIN '{CLEAN_PARQUET_PATH}' t ON a.tx_id = t.tx_id
            JOIN '{ACCOUNTS_PARQUET_PATH}' s ON t.sender_id = s.account_id
            JOIN '{ACCOUNTS_PARQUET_PATH}' r ON t.receiver_id = r.account_id
            ORDER BY a.split, a.raw_score DESC
        ) TO '{TEST_ALERTS_PARQUET}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    con.close()
    print(f"Exported {len(alerts_df):,} explained alerts -> {TEST_ALERTS_PARQUET.name}")

    summary_payload = {
        "best_model": best_name,
        "feature_count": len(MODEL_FEATURES),
        "splits": {
            "train": {"window": f"ts < {VAL_START}", "rows": int(n_train), "positives": int(pos_train), "prevalence": float(pos_train / n_train)},
            "validation": {"window": f"{VAL_START} <= ts < {TEST_NORMAL_START}", "rows": int(len(y_val)), "positives": int(y_val.sum()), "prevalence": float(y_val.mean())},
            "test_normal": {"window": f"{TEST_NORMAL_START} <= ts < {TEST_TAIL_START}", "rows": int(len(y_norm)), "positives": int(y_norm.sum()), "prevalence": float(y_norm.mean())},
            "test_tail": {"window": f"ts >= {TEST_TAIL_START}", "rows": int(len(y_tail)), "positives": int(y_tail.sum()), "prevalence": float(y_tail.mean())},
        },
        "models": summaries,
        "eval_seconds": round(perf_counter() - started, 2),
    }
    EVAL_SUMMARY_JSON.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    CURVES_JSON.write_text(json.dumps(curves_out, indent=2), encoding="utf-8")
    FEATURE_SCHEMA_JSON.write_text(
        json.dumps(
            {
                "model_features": MODEL_FEATURES,
                "categorical_features": CATEGORICAL_FEATURES,
                "numeric_features": NUMERIC_FEATURES,
                "payment_formats": PAYMENT_FORMATS,
                "currencies": CURRENCIES,
                "feature_labels": FEATURE_LABELS,
                "best_model": best_name,
                "xgboost_best_iteration": xgb_ntree,
                "lightgbm_best_iteration": int(timings.get("lightgbm_gbdt", {}).get("best_iteration", lgb_gbdt.best_iteration)),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _export_duckdb_views()
    # Clean old temp score buffers from earlier run.
    old_scores = MODELS_DIR / "_scores"
    if old_scores.is_dir():
        for p in old_scores.glob("*.npy"):
            p.unlink()
        old_scores.rmdir()
    print(f"Evaluation & artifact export complete in {perf_counter() - started:.2f}s.")
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", choices=["baselines", "lightgbm", "xgboost", "eval", "all"], default="all")
    args = parser.parse_args()
    if args.step in ("baselines", "all"):
        step_baselines()
    if args.step in ("lightgbm", "all"):
        step_lightgbm()
    if args.step in ("xgboost", "all"):
        step_xgboost()
    if args.step in ("eval", "all"):
        step_eval()


if __name__ == "__main__":
    main()
