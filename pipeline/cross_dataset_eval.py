"""Resumable cross-dataset benchmarks: zero-shot, Isolation Forest, universal, in-domain, and multi-dataset."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from pipeline.config import (
    ARTIFACTS_DIR,
    CATEGORICAL_FEATURES,
    FEATURE_LABELS,
    FEATURES_PARQUET_PATH,
    MODELS_DIR,
    MODEL_FEATURES,
    PROCESSED_DIR,
    TEST_NORMAL_START,
    TEST_TAIL_START,
    VAL_START,
)
from pipeline.ingest import connect_duckdb
from pipeline.train import _best_f1_threshold, _confusion_at, _precision_recall_at_k

SCHEMA_DEPENDENT = {
    "pay_fmt_id",
    "pay_curr_id",
    "recv_curr_id",
    "is_cross_currency",
    "is_cross_bank",
    "sender_fmt_switch",
}
UNIVERSAL_FEATURES = [f for f in MODEL_FEATURES if f not in SCHEMA_DEPENDENT]
OUT_DIR = ARTIFACTS_DIR / "external_eval"
REPORT_PATH = OUT_DIR / "cross_dataset_report.json"

SAML_DIR = PROCESSED_DIR / "external" / "saml_d"
PAYSIM_DIR = PROCESSED_DIR / "external" / "paysim"

SAML_VAL_START = "2023-05-15 00:00:00"
SAML_TEST_START = "2023-07-01 00:00:00"
PAYSIM_VAL_START = "2022-09-13 12:00:00"   # step 300
PAYSIM_TEST_START = "2022-09-16 10:00:00"  # step 370


def _load_report() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if REPORT_PATH.is_file():
        return json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    return {"datasets": {}, "experiments": {}}


def _save_report(report: dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report["datasets"]["saml_d"] = json.loads((SAML_DIR / "readiness.json").read_text())
    report["datasets"]["paysim"] = json.loads((PAYSIM_DIR / "readiness.json").read_text())
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")


def _load(pq_path: Path, cols: list[str], where_sql: str = "1=1", nan_cols: set[str] | None = None):
    con = connect_duckdb()
    tbl = con.execute(f"SELECT tx_id, label, {', '.join(cols)} FROM '{pq_path}' WHERE {where_sql} ORDER BY tx_id").to_arrow_table()
    con.close()
    tx_ids = tbl["tx_id"].to_numpy()
    y = tbl["label"].to_numpy().astype(np.int8)
    X = np.empty((len(y), len(cols)), dtype=np.float32)
    nan_cols = nan_cols or set()
    for i, c in enumerate(cols):
        if c in nan_cols:
            X[:, i] = np.nan
        else:
            arr = tbl[c].to_numpy().astype(np.float32, copy=False)
            if c in CATEGORICAL_FEATURES:
                arr = np.where(arr < 0, np.nan, arr)
            X[:, i] = arr
    return tx_ids, X, y


def _metrics(y: np.ndarray, scores: np.ndarray, thr: float | None = None) -> dict[str, Any]:
    prev = float(np.mean(y))
    ap = float(average_precision_score(y, scores)) if 0 < prev < 1 else 0.0
    roc = float(roc_auc_score(y, scores)) if 0 < prev < 1 else 0.0
    use_thr = thr if thr is not None else _best_f1_threshold(y, scores)[0]
    cm = _confusion_at(y, scores, use_thr)
    pak = _precision_recall_at_k(y, scores, (100, 500, 1000, 5000))
    return {
        "rows": int(len(y)),
        "positives": int(y.sum()),
        "prevalence": round(prev, 6),
        "pr_auc": round(ap, 5),
        "pr_auc_lift": round(ap / prev, 1) if prev > 0 else 0.0,
        "roc_auc": round(roc, 5),
        "p_at_100": round(pak["100"]["precision"], 4),
        "p_at_500": round(pak["500"]["precision"], 4),
        "p_at_1000": round(pak["1000"]["precision"], 4),
        "r_at_1000": round(pak["1000"]["recall"], 4),
        "p_at_5000": round(pak["5000"]["precision"], 4),
        "r_at_5000": round(pak["5000"]["recall"], 4),
        "precision": round(cm["precision"], 4),
        "recall": round(cm["recall"], 4),
        "f1": round(cm["f1"], 4),
        "tp": cm["tp"],
        "fp": cm["fp"],
        "fn": cm["fn"],
        "alerts": cm["alerts"],
        "threshold": round(use_thr, 5),
    }


def _train_xgb(X_tr, y_tr, X_va, y_va, cols: list[str], num_rounds: int = 100, lr: float = 0.10, weights=None):
    feat_types = ["c" if c in CATEGORICAL_FEATURES else "q" for c in cols]
    dtr = xgb.DMatrix(X_tr, label=y_tr, weight=weights, feature_names=cols, feature_types=feat_types, enable_categorical=True)
    dva = xgb.DMatrix(X_va, label=y_va, feature_names=cols, feature_types=feat_types, enable_categorical=True)
    params = {
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "tree_method": "hist",
        "max_bin": 128,
        "max_depth": 6,
        "learning_rate": lr,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 10.0,
        "reg_lambda": 2.0,
        "nthread": 4,
        "seed": 42,
    }
    model = xgb.train(params, dtr, num_boost_round=num_rounds, evals=[(dva, "val")], early_stopping_rounds=20, verbose_eval=False)
    return model, model.best_iteration + 1, feat_types


def _predict_xgb(model, ntree: int, feat_types: list[str], cols: list[str], X: np.ndarray) -> np.ndarray:
    dm = xgb.DMatrix(X, feature_names=cols, feature_types=feat_types, enable_categorical=True)
    return model.predict(dm, iteration_range=(0, ntree)).astype(np.float32)


def _top_gain(model: xgb.Booster, cols: list[str], k: int = 10) -> list[dict[str, Any]]:
    gm = model.get_score(importance_type="gain")
    tot = sum(gm.values()) or 1.0
    rows = [{"feature": f, "label": FEATURE_LABELS.get(f, f), "gain_share": round(gm.get(f, 0.0) / tot, 4)} for f in cols]
    rows.sort(key=lambda r: -r["gain_share"])
    return rows[:k]


def _isolation_forest_score(X_score: np.ndarray, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X_score), size=min(100_000, len(X_score)), replace=False)
    fit_arr = np.sign(np.nan_to_num(X_score[idx], nan=0.0, posinf=1e12, neginf=-1e12)) * np.log1p(
        np.abs(np.nan_to_num(X_score[idx], nan=0.0, posinf=1e12, neginf=-1e12))
    )
    scaler = StandardScaler().fit(fit_arr)
    iso = IsolationForest(n_estimators=120, max_samples=256, n_jobs=4, random_state=seed)
    iso.fit(np.clip(scaler.transform(fit_arr), -10, 10))
    out = np.empty(len(X_score), dtype=np.float32)
    for s in range(0, len(X_score), 250_000):
        raw = np.nan_to_num(X_score[s : s + 250_000], nan=0.0, posinf=1e12, neginf=-1e12)
        ch = np.sign(raw) * np.log1p(np.abs(raw))
        out[s : s + 250_000] = (-iso.score_samples(np.clip(scaler.transform(ch), -10, 10))).astype(np.float32)
    return out


def _saml_typology_breakdown(tx_ids: np.ndarray, scores: np.ndarray, thr: float) -> list[dict[str, Any]]:
    con = connect_duckdb()
    df_meta = con.execute(f"SELECT tx_id, typology, label FROM '{SAML_DIR / 'metadata.parquet'}'").df()
    con.close()
    m = pd.DataFrame({"tx_id": tx_ids, "score": scores}).merge(df_meta, on="tx_id", how="inner")
    pos = m[m["label"] == 1]
    rows = []
    for typ, grp in pos.groupby("typology"):
        hits = int((grp["score"] >= thr).sum())
        rows.append({"typology": typ, "count": int(len(grp)), "caught_top1pct": hits, "recall_top1pct": round(hits / len(grp), 4)})
    rows.sort(key=lambda r: -r["count"])
    return rows


def exp_ab() -> None:
    report = _load_report()
    schema = json.loads((MODELS_DIR / "feature_schema.json").read_text())
    hi_model = xgb.Booster()
    hi_model.load_model(str(MODELS_DIR / "xgboost_gbdt.json"))
    hi_ntree = int(schema["xgboost_best_iteration"])
    hi_ft = ["c" if c in CATEGORICAL_FEATURES else "q" for c in MODEL_FEATURES]
    hi_summary = json.loads((ARTIFACTS_DIR / "metrics" / "summary.json").read_text())
    hi_thr = float(next(m for m in hi_summary["models"] if m["model"] == "xgboost_gbdt")["val_selected_threshold"])

    print("=== EXP A: BLIND ZERO-SHOT (HI-Medium 42f model) ===")
    t0 = perf_counter()
    s_tx, s_X42, s_y = _load(SAML_DIR / "features.parquet", MODEL_FEATURES, f"ts >= TIMESTAMP '{SAML_TEST_START}'")
    s_zs = _predict_xgb(hi_model, hi_ntree, hi_ft, MODEL_FEATURES, s_X42)
    a_saml_hi = _metrics(s_y, s_zs, thr=hi_thr)
    a_saml_opt = _metrics(s_y, s_zs, thr=None)
    typ_zs = _saml_typology_breakdown(s_tx, s_zs, thr=float(np.quantile(s_zs, 0.99)))
    del s_X42; gc.collect()

    _, p_X42, p_y = _load(
        PAYSIM_DIR / "features.parquet", MODEL_FEATURES, f"ts >= TIMESTAMP '{PAYSIM_TEST_START}'",
        nan_cols={"is_cross_bank", "is_cross_currency"},
    )
    p_zs = _predict_xgb(hi_model, hi_ntree, hi_ft, MODEL_FEATURES, p_X42)
    a_pay_hi = _metrics(p_y, p_zs, thr=hi_thr)
    a_pay_opt = _metrics(p_y, p_zs, thr=None)
    del p_X42; gc.collect()

    print("  SAML-D @ HI-thr:", a_saml_hi)
    print("  SAML-D @ oracle:", a_saml_opt)
    print("  PaySim @ HI-thr:", a_pay_hi)
    print("  PaySim @ oracle:", a_pay_opt)
    report["experiments"]["A_zeroshot_hi42"] = {
        "saml_d_at_hi_threshold": a_saml_hi,
        "saml_d_at_oracle_f1_threshold": a_saml_opt,
        "saml_d_typology_top1pct": typ_zs,
        "paysim_at_hi_threshold": a_pay_hi,
        "paysim_at_oracle_f1_threshold": a_pay_opt,
        "seconds": round(perf_counter() - t0, 1),
    }

    print("\n=== EXP B: UNSUPERVISED ISOLATION FOREST (0 labels) ===")
    t0 = perf_counter()
    _, s_Xu, s_yu = _load(SAML_DIR / "features.parquet", UNIVERSAL_FEATURES, f"ts >= TIMESTAMP '{SAML_TEST_START}'")
    b_saml = _metrics(s_yu, _isolation_forest_score(s_Xu))
    del s_Xu; gc.collect()
    _, p_Xu, p_yu = _load(PAYSIM_DIR / "features.parquet", UNIVERSAL_FEATURES, f"ts >= TIMESTAMP '{PAYSIM_TEST_START}'")
    b_pay = _metrics(p_yu, _isolation_forest_score(p_Xu))
    del p_Xu; gc.collect()
    print("  SAML-D IsolationForest:", b_saml)
    print("  PaySim IsolationForest:", b_pay)
    report["experiments"]["B_unsupervised_isolation_forest"] = {"saml_d": b_saml, "paysim": b_pay, "seconds": round(perf_counter() - t0, 1)}
    _save_report(report)


def exp_c() -> None:
    report = _load_report()
    print(f"=== EXP C: UNIVERSAL ({len(UNIVERSAL_FEATURES)}f) trained on HI-Medium only ===")
    t0 = perf_counter()
    _, hi_Xtr, hi_ytr = _load(FEATURES_PARQUET_PATH, UNIVERSAL_FEATURES, f"ts < TIMESTAMP '{VAL_START}'")
    _, hi_Xva, hi_yva = _load(FEATURES_PARQUET_PATH, UNIVERSAL_FEATURES, f"ts >= TIMESTAMP '{VAL_START}' AND ts < TIMESTAMP '{TEST_NORMAL_START}'")
    u_hi, u_hi_n, u_hi_ft = _train_xgb(hi_Xtr, hi_ytr, hi_Xva, hi_yva, UNIVERSAL_FEATURES, num_rounds=80, lr=0.10)
    u_hi.save_model(str(MODELS_DIR / "universal_xgb_hi_medium.json"))
    hi_u_thr, _ = _best_f1_threshold(hi_yva, _predict_xgb(u_hi, u_hi_n, u_hi_ft, UNIVERSAL_FEATURES, hi_Xva))
    del hi_Xtr, hi_ytr, hi_Xva, hi_yva; gc.collect()

    _, hi_Xte, hi_yte = _load(FEATURES_PARQUET_PATH, UNIVERSAL_FEATURES, f"ts >= TIMESTAMP '{TEST_NORMAL_START}' AND ts < TIMESTAMP '{TEST_TAIL_START}'")
    c_hi = _metrics(hi_yte, _predict_xgb(u_hi, u_hi_n, u_hi_ft, UNIVERSAL_FEATURES, hi_Xte), thr=hi_u_thr)
    del hi_Xte, hi_yte; gc.collect()
    _, s_Xu, s_yu = _load(SAML_DIR / "features.parquet", UNIVERSAL_FEATURES, f"ts >= TIMESTAMP '{SAML_TEST_START}'")
    c_saml = _metrics(s_yu, _predict_xgb(u_hi, u_hi_n, u_hi_ft, UNIVERSAL_FEATURES, s_Xu), thr=hi_u_thr)
    c_saml_opt = _metrics(s_yu, _predict_xgb(u_hi, u_hi_n, u_hi_ft, UNIVERSAL_FEATURES, s_Xu), thr=None)
    del s_Xu; gc.collect()
    _, p_Xu, p_yu = _load(PAYSIM_DIR / "features.parquet", UNIVERSAL_FEATURES, f"ts >= TIMESTAMP '{PAYSIM_TEST_START}'")
    c_pay = _metrics(p_yu, _predict_xgb(u_hi, u_hi_n, u_hi_ft, UNIVERSAL_FEATURES, p_Xu), thr=hi_u_thr)
    c_pay_opt = _metrics(p_yu, _predict_xgb(u_hi, u_hi_n, u_hi_ft, UNIVERSAL_FEATURES, p_Xu), thr=None)
    print("  HI-Medium (u36):", c_hi)
    print("  SAML-D    (u36 zero-shot):", c_saml, "oracle:", c_saml_opt)
    print("  PaySim    (u36 zero-shot):", c_pay, "oracle:", c_pay_opt)
    report["experiments"]["C_universal36_trained_hi_only"] = {
        "feature_count": len(UNIVERSAL_FEATURES),
        "best_iteration": u_hi_n,
        "top_features": _top_gain(u_hi, UNIVERSAL_FEATURES, 10),
        "hi_medium_normal_test": c_hi,
        "saml_d_zeroshot": c_saml,
        "saml_d_oracle_f1": c_saml_opt,
        "paysim_zeroshot": c_pay,
        "paysim_oracle_f1": c_pay_opt,
        "seconds": round(perf_counter() - t0, 1),
    }
    _save_report(report)


def exp_d() -> None:
    report = _load_report()
    print("=== EXP D: IN-DOMAIN BENCHMARKS (SAML-D & PaySim native splits) ===")
    t0 = perf_counter()
    _, sx_tr, sy_tr = _load(SAML_DIR / "features.parquet", UNIVERSAL_FEATURES, f"ts < TIMESTAMP '{SAML_VAL_START}'")
    _, sx_va, sy_va = _load(SAML_DIR / "features.parquet", UNIVERSAL_FEATURES, f"ts >= TIMESTAMP '{SAML_VAL_START}' AND ts < TIMESTAMP '{SAML_TEST_START}'")
    s_tx, sx_te, sy_te = _load(SAML_DIR / "features.parquet", UNIVERSAL_FEATURES, f"ts >= TIMESTAMP '{SAML_TEST_START}'")

    sm_u, sm_u_n, sm_u_ft = _train_xgb(sx_tr, sy_tr, sx_va, sy_va, UNIVERSAL_FEATURES, num_rounds=100, lr=0.08)
    sm_thr, _ = _best_f1_threshold(sy_va, _predict_xgb(sm_u, sm_u_n, sm_u_ft, UNIVERSAL_FEATURES, sx_va))
    sm_te_s = _predict_xgb(sm_u, sm_u_n, sm_u_ft, UNIVERSAL_FEATURES, sx_te)
    d_saml_u = _metrics(sy_te, sm_te_s, thr=sm_thr)
    typ_u = _saml_typology_breakdown(s_tx, sm_te_s, thr=float(np.quantile(sm_te_s, 0.99)))
    print("  SAML-D in-domain (u36):     ", d_saml_u)

    con = connect_duckdb()
    s_nat = con.execute(
        f"""
        SELECT dense_rank() OVER (ORDER BY pay_fmt) - 1 AS nat_fmt,
               dense_rank() OVER (ORDER BY pay_curr) - 1 AS nat_pcurr,
               dense_rank() OVER (ORDER BY recv_curr) - 1 AS nat_rcurr,
               CAST(from_bank != to_bank AS TINYINT) AS nat_cross_loc,
               CAST(pay_curr != recv_curr AS TINYINT) AS nat_cross_curr
        FROM '{SAML_DIR / "metadata.parquet"}' ORDER BY tx_id
        """
    ).to_arrow_table()
    s_sp = con.execute(f"SELECT CASE WHEN ts < TIMESTAMP '{SAML_VAL_START}' THEN 0 WHEN ts < TIMESTAMP '{SAML_TEST_START}' THEN 1 ELSE 2 END AS sp FROM '{SAML_DIR / 'features.parquet'}' ORDER BY tx_id").to_arrow_table()["sp"].to_numpy()
    con.close()
    nat_mat = np.column_stack([s_nat[c].to_numpy().astype(np.float32) for c in ("nat_fmt", "nat_pcurr", "nat_rcurr", "nat_cross_loc", "nat_cross_curr")])
    nat_cols = UNIVERSAL_FEATURES + ["nat_fmt", "nat_pcurr", "nat_rcurr", "nat_cross_loc", "nat_cross_curr"]
    nat_ft = ["q"] * len(UNIVERSAL_FEATURES) + ["c", "c", "c", "q", "q"]
    dtr = xgb.DMatrix(np.hstack([sx_tr, nat_mat[s_sp == 0]]), label=sy_tr, feature_names=nat_cols, feature_types=nat_ft, enable_categorical=True)
    dva = xgb.DMatrix(np.hstack([sx_va, nat_mat[s_sp == 1]]), label=sy_va, feature_names=nat_cols, feature_types=nat_ft, enable_categorical=True)
    dte = xgb.DMatrix(np.hstack([sx_te, nat_mat[s_sp == 2]]), feature_names=nat_cols, feature_types=nat_ft, enable_categorical=True)
    sm_nat = xgb.train(
        {"objective": "binary:logistic", "eval_metric": "aucpr", "tree_method": "hist", "max_bin": 128, "max_depth": 6, "learning_rate": 0.08, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 10.0, "reg_lambda": 2.0, "nthread": 4, "seed": 42},
        dtr, num_boost_round=120, evals=[(dva, "val")], early_stopping_rounds=20, verbose_eval=False,
    )
    sm_nat.save_model(str(MODELS_DIR / "saml_d_native_xgb.json"))
    sm_nat_n = sm_nat.best_iteration + 1
    sn_thr, _ = _best_f1_threshold(sy_va, sm_nat.predict(dva, iteration_range=(0, sm_nat_n)))
    sn_te_s = sm_nat.predict(dte, iteration_range=(0, sm_nat_n)).astype(np.float32)
    d_saml_nat = _metrics(sy_te, sn_te_s, thr=sn_thr)
    typ_nat = _saml_typology_breakdown(s_tx, sn_te_s, thr=float(np.quantile(sn_te_s, 0.99)))
    print("  SAML-D in-domain (nat41):   ", d_saml_nat)
    saml_nat_top = _top_gain(sm_nat, nat_cols, 10)
    del sx_tr, sx_va, sx_te, s_nat, nat_mat, s_sp, dtr, dva, dte; gc.collect()

    _, px_tr, py_tr = _load(PAYSIM_DIR / "features.parquet", UNIVERSAL_FEATURES, f"ts < TIMESTAMP '{PAYSIM_VAL_START}'")
    _, px_va, py_va = _load(PAYSIM_DIR / "features.parquet", UNIVERSAL_FEATURES, f"ts >= TIMESTAMP '{PAYSIM_VAL_START}' AND ts < TIMESTAMP '{PAYSIM_TEST_START}'")
    _, px_te, py_te = _load(PAYSIM_DIR / "features.parquet", UNIVERSAL_FEATURES, f"ts >= TIMESTAMP '{PAYSIM_TEST_START}'")
    pm_u, pm_u_n, pm_u_ft = _train_xgb(px_tr, py_tr, px_va, py_va, UNIVERSAL_FEATURES, num_rounds=100, lr=0.08)
    pm_thr, _ = _best_f1_threshold(py_va, _predict_xgb(pm_u, pm_u_n, pm_u_ft, UNIVERSAL_FEATURES, px_va))
    d_pay_u = _metrics(py_te, _predict_xgb(pm_u, pm_u_n, pm_u_ft, UNIVERSAL_FEATURES, px_te), thr=pm_thr)
    print("  PaySim in-domain (u36):     ", d_pay_u)

    con = connect_duckdb()
    p_nat = con.execute(f"SELECT dense_rank() OVER (ORDER BY pay_fmt) - 1 AS nat_fmt FROM '{PAYSIM_DIR / 'metadata.parquet'}' ORDER BY tx_id").to_arrow_table()["nat_fmt"].to_numpy().astype(np.float32).reshape(-1, 1)
    p_sp = con.execute(f"SELECT CASE WHEN ts < TIMESTAMP '{PAYSIM_VAL_START}' THEN 0 WHEN ts < TIMESTAMP '{PAYSIM_TEST_START}' THEN 1 ELSE 2 END AS sp FROM '{PAYSIM_DIR / 'features.parquet'}' ORDER BY tx_id").to_arrow_table()["sp"].to_numpy()
    con.close()
    pnat_cols = UNIVERSAL_FEATURES + ["nat_fmt"]
    pnat_ft = ["q"] * len(UNIVERSAL_FEATURES) + ["c"]
    dtr = xgb.DMatrix(np.hstack([px_tr, p_nat[p_sp == 0]]), label=py_tr, feature_names=pnat_cols, feature_types=pnat_ft, enable_categorical=True)
    dva = xgb.DMatrix(np.hstack([px_va, p_nat[p_sp == 1]]), label=py_va, feature_names=pnat_cols, feature_types=pnat_ft, enable_categorical=True)
    dte = xgb.DMatrix(np.hstack([px_te, p_nat[p_sp == 2]]), feature_names=pnat_cols, feature_types=pnat_ft, enable_categorical=True)
    pm_nat = xgb.train(
        {"objective": "binary:logistic", "eval_metric": "aucpr", "tree_method": "hist", "max_bin": 128, "max_depth": 6, "learning_rate": 0.08, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 10.0, "reg_lambda": 2.0, "nthread": 4, "seed": 42},
        dtr, num_boost_round=120, evals=[(dva, "val")], early_stopping_rounds=20, verbose_eval=False,
    )
    pm_nat.save_model(str(MODELS_DIR / "paysim_native_xgb.json"))
    pm_nat_n = pm_nat.best_iteration + 1
    pn_thr, _ = _best_f1_threshold(py_va, pm_nat.predict(dva, iteration_range=(0, pm_nat_n)))
    d_pay_nat = _metrics(py_te, pm_nat.predict(dte, iteration_range=(0, pm_nat_n)), thr=pn_thr)
    print("  PaySim in-domain (nat37):   ", d_pay_nat)

    report["experiments"]["D_in_domain"] = {
        "saml_d_universal36": d_saml_u,
        "saml_d_native41": d_saml_nat,
        "saml_d_native_top_features": saml_nat_top,
        "saml_d_typology_universal_top1pct": typ_u,
        "saml_d_typology_native_top1pct": typ_nat,
        "paysim_universal36": d_pay_u,
        "paysim_native37": d_pay_nat,
        "paysim_native_top_features": _top_gain(pm_nat, pnat_cols, 10),
        "seconds": round(perf_counter() - t0, 1),
    }
    _save_report(report)


def exp_e() -> None:
    report = _load_report()
    print("=== EXP E: MULTI-DATASET UNIVERSAL MODEL (HI-Medium + SAML-D + PaySim) ===")
    t0 = perf_counter()
    _, hi_tr, hi_y = _load(FEATURES_PARQUET_PATH, UNIVERSAL_FEATURES, f"ts < TIMESTAMP '{VAL_START}'")
    _, s_tr, s_y = _load(SAML_DIR / "features.parquet", UNIVERSAL_FEATURES, f"ts < TIMESTAMP '{SAML_VAL_START}'")
    _, p_tr, p_y = _load(PAYSIM_DIR / "features.parquet", UNIVERSAL_FEATURES, f"ts < TIMESTAMP '{PAYSIM_VAL_START}'")
    w_tr = np.concatenate([
        np.full(len(hi_y), 1.0, dtype=np.float32),
        np.full(len(s_y), len(hi_y) / len(s_y), dtype=np.float32),
        np.full(len(p_y), len(hi_y) / len(p_y), dtype=np.float32),
    ])
    X_tr = np.vstack([hi_tr, s_tr, p_tr])
    y_tr = np.concatenate([hi_y, s_y, p_y])
    n_hi, n_s, n_p = len(hi_y), len(s_y), len(p_y)
    del hi_tr, s_tr, p_tr, hi_y, s_y, p_y; gc.collect()

    _, hi_va, hi_vy = _load(FEATURES_PARQUET_PATH, UNIVERSAL_FEATURES, f"ts >= TIMESTAMP '{VAL_START}' AND ts < TIMESTAMP '{TEST_NORMAL_START}'")
    _, s_va, s_vy = _load(SAML_DIR / "features.parquet", UNIVERSAL_FEATURES, f"ts >= TIMESTAMP '{SAML_VAL_START}' AND ts < TIMESTAMP '{SAML_TEST_START}'")
    _, p_va, p_vy = _load(PAYSIM_DIR / "features.parquet", UNIVERSAL_FEATURES, f"ts >= TIMESTAMP '{PAYSIM_VAL_START}' AND ts < TIMESTAMP '{PAYSIM_TEST_START}'")
    X_va = np.vstack([hi_va, s_va, p_va])
    y_va = np.concatenate([hi_vy, s_vy, p_vy])
    del hi_va, s_va, p_va, hi_vy, s_vy, p_vy; gc.collect()

    dtr = xgb.DMatrix(X_tr, label=y_tr, weight=w_tr, feature_names=UNIVERSAL_FEATURES)
    dva = xgb.DMatrix(X_va, label=y_va, feature_names=UNIVERSAL_FEATURES)
    del X_tr, y_tr, w_tr, X_va, y_va; gc.collect()

    uni = xgb.train(
        {"objective": "binary:logistic", "eval_metric": "aucpr", "tree_method": "hist", "max_bin": 128, "max_depth": 6, "learning_rate": 0.10, "subsample": 0.7, "colsample_bytree": 0.8, "min_child_weight": 15.0, "reg_lambda": 2.0, "nthread": 4, "seed": 42},
        dtr, num_boost_round=80, evals=[(dva, "val")], early_stopping_rounds=15, verbose_eval=False,
    )
    uni.save_model(str(MODELS_DIR / "universal_xgb_multi.json"))
    uni_n = uni.best_iteration + 1
    del dtr, dva; gc.collect()

    _, hi_te, hi_ty = _load(FEATURES_PARQUET_PATH, UNIVERSAL_FEATURES, f"ts >= TIMESTAMP '{TEST_NORMAL_START}' AND ts < TIMESTAMP '{TEST_TAIL_START}'")
    e_hi = _metrics(hi_ty, uni.predict(xgb.DMatrix(hi_te, feature_names=UNIVERSAL_FEATURES), iteration_range=(0, uni_n)))
    del hi_te, hi_ty; gc.collect()
    _, s_te, s_ty = _load(SAML_DIR / "features.parquet", UNIVERSAL_FEATURES, f"ts >= TIMESTAMP '{SAML_TEST_START}'")
    e_saml = _metrics(s_ty, uni.predict(xgb.DMatrix(s_te, feature_names=UNIVERSAL_FEATURES), iteration_range=(0, uni_n)))
    del s_te, s_ty; gc.collect()
    _, p_te, p_ty = _load(PAYSIM_DIR / "features.parquet", UNIVERSAL_FEATURES, f"ts >= TIMESTAMP '{PAYSIM_TEST_START}'")
    e_pay = _metrics(p_ty, uni.predict(xgb.DMatrix(p_te, feature_names=UNIVERSAL_FEATURES), iteration_range=(0, uni_n)))
    print("  Multi-Universal -> HI-Medium:", e_hi)
    print("  Multi-Universal -> SAML-D:   ", e_saml)
    print("  Multi-Universal -> PaySim:   ", e_pay)

    report["experiments"]["E_multi_dataset_universal"] = {
        "train_counts": {"hi_medium": n_hi, "saml_d": n_s, "paysim": n_p, "total": n_hi + n_s + n_p},
        "best_iteration": uni_n,
        "top_features": _top_gain(uni, UNIVERSAL_FEATURES, 10),
        "hi_medium_normal_test": e_hi,
        "saml_d_test": e_saml,
        "paysim_test": e_pay,
        "seconds": round(perf_counter() - t0, 1),
    }
    _save_report(report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", choices=["AB", "C", "D", "E", "all"], required=True)
    args = parser.parse_args()
    if args.exp in ("AB", "all"):
        exp_ab()
    if args.exp in ("C", "all"):
        exp_c()
    if args.exp in ("D", "all"):
        exp_d()
    if args.exp in ("E", "all"):
        exp_e()


if __name__ == "__main__":
    main()
