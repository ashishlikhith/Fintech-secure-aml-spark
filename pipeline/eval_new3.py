"""Stress-test AML v2 models, router, and anomaly lane on BankSim, Sparkov, and FinFraud 5M."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

from pipeline.adapter import FORMAT_ALIASES, _sql_case_ci
from pipeline.anomaly import fit_score_unsupervised_ensemble
from pipeline.config import (
    ARTIFACTS_DIR,
    CATEGORICAL_FEATURES,
    MODEL_REGISTRY_JSON,
    PAYMENT_FORMATS,
    PROCESSED_DIR,
)
from pipeline.features import build_features
from pipeline.features_v2 import build_extra_features
from pipeline.ingest import connect_duckdb
from pipeline.router import inspect_dataset, load_v2_matrix, rank_budget_alerts, select_strategy
from pipeline.train import _best_f1_threshold, _confusion_at, _precision_recall_at_k

RAW_DIR = Path("data/external_new")
OUT_ROOT = PROCESSED_DIR / "external"
REPORT_PATH = ARTIFACTS_DIR / "v2" / "metrics" / "new3_stress_test_report.json"
CAT_SET = set(CATEGORICAL_FEATURES)


def _strip_sq(expr: str) -> str:
    return f"trim(replace(CAST({expr} AS VARCHAR), chr(39), ''))"


def _adapt_from_staged(con, out_dir: Path, has_banks: bool, has_curr: bool, fx_to_usd: float = 1.0, pf_alias: bool = False) -> tuple[Path, Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_pq = out_dir / "transactions.parquet"
    accounts_pq = out_dir / "accounts.parquet"
    feat_pq = out_dir / "features.parquet"
    extra_pq = out_dir / "extra_features.parquet"
    meta_pq = out_dir / "metadata.parquet"

    con.execute(
        f"""
        COPY (
            SELECT CAST(row_number() OVER (ORDER BY acct) - 1 AS INTEGER) AS account_id,
                   acct AS account_key, '' AS bank, acct
            FROM (SELECT from_acct AS acct FROM staged UNION SELECT to_acct AS acct FROM staged)
        ) TO '{accounts_pq}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    pf_expr = _sql_case_ci("d.pay_fmt", FORMAT_ALIASES, PAYMENT_FORMATS) if pf_alias else "CAST(-1 AS TINYINT)"
    con.execute(
        f"""
        CREATE TEMP TABLE numbered AS
        SELECT
            CAST(row_number() OVER (ORDER BY d.ts, s.account_id, r.account_id, d.amt_paid, d.pay_fmt) - 1 AS BIGINT) AS tx_id,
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
            d.amt_paid * {fx_to_usd} AS amt_usd,
            d.amt_paid * {fx_to_usd} AS amt_recv_usd,
            {pf_expr} AS pay_fmt_id,
            CAST(-1 AS TINYINT) AS pay_curr_id,
            CAST(-1 AS TINYINT) AS recv_curr_id,
            d.label
        FROM staged d
        JOIN '{accounts_pq}' s ON d.from_acct = s.account_key
        JOIN '{accounts_pq}' r ON d.to_acct = r.account_key
        """
    )
    con.execute(f"COPY (SELECT * FROM numbered ORDER BY tx_id) TO '{clean_pq}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 500000)")
    con.execute(f"COPY (SELECT tx_id, pay_fmt, from_bank, to_bank, label FROM numbered ORDER BY tx_id) TO '{meta_pq}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    return clean_pq, feat_pq, extra_pq, meta_pq


def adapt_banksim() -> dict[str, Any]:
    out_dir = OUT_ROOT / "banksim"
    t0 = perf_counter()
    con = connect_duckdb()
    con.execute(
        f"""
        CREATE TEMP TABLE staged AS
        SELECT
            TIMESTAMP '2020-01-01 00:00:00' + CAST(step AS BIGINT) * INTERVAL 1 DAY AS ts,
            {_strip_sq('customer')} AS from_acct,
            {_strip_sq('merchant')} AS to_acct,
            'UNK' AS from_bank,
            'UNK' AS to_bank,
            CAST(amount AS DOUBLE) AS amt_paid,
            'EUR' AS pay_curr,
            'EUR' AS recv_curr,
            {_strip_sq('category')} AS pay_fmt,
            CAST(fraud AS TINYINT) AS label
        FROM read_csv_auto('{RAW_DIR / "bs140513_032310.csv"}')
        WHERE amount IS NOT NULL AND amount >= 0 AND fraud IN (0, 1)
        """
    )
    clean_pq, feat_pq, extra_pq, meta_pq = _adapt_from_staged(con, out_dir, False, False, fx_to_usd=1.10, pf_alias=False)
    n = int(con.execute(f"SELECT count(*) FROM '{clean_pq}'").fetchone()[0])
    pos = int(con.execute(f"SELECT sum(label) FROM '{clean_pq}'").fetchone()[0])
    con.close()
    print(f"[adapt BankSim] {n:,} rows, pos={pos:,} ({perf_counter() - t0:.1f}s)")
    build_features(clean_pq, feat_pq, out_dir / "_tmp1")
    build_extra_features(clean_pq, feat_pq, extra_pq, out_dir / "_tmp2")
    return {
        "name": "BankSim",
        "dir": out_dir,
        "has_bank_ids": False,
        "has_currencies": False,
        "val_start": "2020-04-18 00:00:00",   # ~step 108 (60% train)
        "test_start": "2020-05-24 00:00:00",  # ~step 144 (20% val, 20% test)
        "schema_match_vs_hi": "5/11 (45.5%)",
        "notes": "Daily step granularity (no hour/min), EUR scaled at 1.10 USD, bipartite customer->merchant graph, 15 merchant categories.",
    }


def adapt_sparkov() -> dict[str, Any]:
    out_dir = OUT_ROOT / "sparkov"
    t0 = perf_counter()
    con = connect_duckdb()
    con.execute(
        f"""
        CREATE TEMP TABLE staged AS
        SELECT
            CAST(trans_date_trans_time AS TIMESTAMP) AS ts,
            trim(CAST(cc_num AS VARCHAR)) AS from_acct,
            trim(CAST(merchant AS VARCHAR)) AS to_acct,
            'UNK' AS from_bank,
            'UNK' AS to_bank,
            CAST(amt AS DOUBLE) AS amt_paid,
            'USD' AS pay_curr,
            'USD' AS recv_curr,
            trim(CAST(category AS VARCHAR)) AS pay_fmt,
            CAST(is_fraud AS TINYINT) AS label
        FROM (
            SELECT trans_date_trans_time, cc_num, merchant, category, amt, is_fraud FROM read_csv_auto('{RAW_DIR / "fraudTrain.csv"}')
            UNION ALL
            SELECT trans_date_trans_time, cc_num, merchant, category, amt, is_fraud FROM read_csv_auto('{RAW_DIR / "fraudTest.csv"}')
        )
        WHERE amt IS NOT NULL AND amt >= 0 AND is_fraud IN (0, 1)
        """
    )
    clean_pq, feat_pq, extra_pq, meta_pq = _adapt_from_staged(con, out_dir, False, False, fx_to_usd=1.0, pf_alias=False)
    n = int(con.execute(f"SELECT count(*) FROM '{clean_pq}'").fetchone()[0])
    pos = int(con.execute(f"SELECT sum(label) FROM '{clean_pq}'").fetchone()[0])
    con.close()
    print(f"[adapt Sparkov] {n:,} rows, pos={pos:,} ({perf_counter() - t0:.1f}s)")
    build_features(clean_pq, feat_pq, out_dir / "_tmp1")
    build_extra_features(clean_pq, feat_pq, extra_pq, out_dir / "_tmp2")
    return {
        "name": "Sparkov",
        "dir": out_dir,
        "has_bank_ids": False,
        "has_currencies": False,
        "val_start": "2020-03-06 00:00:00",   # chronological inside fraudTrain
        "test_start": "2020-06-21 12:14:25",  # official fraudTest start
        "schema_match_vs_hi": "5/11 (45.5%)",
        "notes": "Official fraudTrain+fraudTest merged chronologically for causal cardholder history; second-level timestamps, USD, ~1k cards x 693 merchants.",
    }


def adapt_finfraud() -> dict[str, Any]:
    out_dir = OUT_ROOT / "finfraud5m"
    t0 = perf_counter()
    con = connect_duckdb()
    con.execute(
        f"""
        CREATE TEMP TABLE staged AS
        SELECT
            CAST(timestamp AS TIMESTAMP) AS ts,
            trim(CAST(sender_account AS VARCHAR)) AS from_acct,
            trim(CAST(receiver_account AS VARCHAR)) AS to_acct,
            trim(CAST(location AS VARCHAR)) AS from_bank,
            trim(CAST(location AS VARCHAR)) AS to_bank,
            CAST(amount AS DOUBLE) AS amt_paid,
            'USD' AS pay_curr,
            'USD' AS recv_curr,
            trim(CAST(payment_channel AS VARCHAR)) AS pay_fmt,
            CAST(is_fraud AS TINYINT) AS label
        FROM read_csv_auto('{RAW_DIR / "financial_fraud_detection_dataset.csv"}')
        WHERE amount IS NOT NULL AND amount >= 0 AND is_fraud IS NOT NULL
        """
    )
    clean_pq, feat_pq, extra_pq, meta_pq = _adapt_from_staged(con, out_dir, False, False, fx_to_usd=1.0, pf_alias=True)
    # Also save native extra columns on metadata for signal-existence test!
    con.execute(
        f"""
        COPY (
            SELECT
                ROW_NUMBER() OVER (
                    ORDER BY CAST(timestamp AS TIMESTAMP),
                             trim(CAST(sender_account AS VARCHAR)),
                             trim(CAST(receiver_account AS VARCHAR)),
                             CAST(amount AS DOUBLE),
                             trim(CAST(payment_channel AS VARCHAR))
                ) - 1 AS rn,
                CAST(is_fraud AS TINYINT) AS raw_label,
                COALESCE(time_since_last_transaction, -1.0) AS nat_tslt,
                COALESCE(spending_deviation_score, 0.0) AS nat_spend_dev,
                CAST(COALESCE(velocity_score, 0) AS DOUBLE) AS nat_vel,
                COALESCE(geo_anomaly_score, 0.0) AS nat_geo,
                transaction_type AS nat_tx_type,
                device_used AS nat_device,
                merchant_category AS nat_mcat
            FROM read_csv_auto('{RAW_DIR / "financial_fraud_detection_dataset.csv"}')
            WHERE amount IS NOT NULL AND amount >= 0 AND is_fraud IS NOT NULL
        ) TO '{out_dir / "native_signal.parquet"}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    n = int(con.execute(f"SELECT count(*) FROM '{clean_pq}'").fetchone()[0])
    pos = int(con.execute(f"SELECT sum(label) FROM '{clean_pq}'").fetchone()[0])
    con.close()
    print(f"[adapt FinFraud5M] {n:,} rows, pos={pos:,} ({perf_counter() - t0:.1f}s)")
    build_features(clean_pq, feat_pq, out_dir / "_tmp1")
    build_extra_features(clean_pq, feat_pq, extra_pq, out_dir / "_tmp2")
    return {
        "name": "FinFraud5M",
        "dir": out_dir,
        "has_bank_ids": False,
        "has_currencies": False,
        "val_start": "2023-08-08 00:00:00",   # 60% train
        "test_start": "2023-10-20 00:00:00",  # 20% val, 20% test
        "schema_match_vs_hi": "6/11 (54.5%)",
        "notes": "5M synthetic rows; audit showed 100% of positives share fraud_type=card_not_present with flat ~3.59% rates across channels/types/cities/devices.",
    }


def _metrics(y: np.ndarray, scores: np.ndarray, thr: float | None = None) -> dict[str, Any]:
    prev = float(np.mean(y))
    ap = float(average_precision_score(y, scores)) if 0 < prev < 1 else 0.0
    roc = float(roc_auc_score(y, scores)) if 0 < prev < 1 else 0.0
    use_thr = thr if thr is not None else _best_f1_threshold(y, scores)[0]
    cm = _confusion_at(y, scores, use_thr)
    pak = _precision_recall_at_k(y, scores, (100, 500, 1000, 5000))
    budgets = {}
    pos = int(y.sum())
    for pct in (0.1, 0.25, 0.5, 1.0, 2.0):
        m = rank_budget_alerts(scores, top_pct=pct)
        tp = int(np.count_nonzero(m & (y == 1)))
        al = int(m.sum())
        budgets[f"top_{pct:g}pct"] = {"alerts": al, "tp": tp, "precision": round(tp / al, 4) if al else 0.0, "recall": round(tp / pos, 4) if pos else 0.0}
    return {
        "rows": int(len(y)),
        "positives": pos,
        "prevalence": round(prev, 6),
        "pr_auc": round(ap, 5),
        "pr_auc_lift": round(ap / prev, 2) if prev > 0 else 0.0,
        "roc_auc": round(roc, 5),
        "p_at_100": round(pak["100"]["precision"], 4),
        "p_at_500": round(pak["500"]["precision"], 4),
        "p_at_1000": round(pak["1000"]["precision"], 4),
        "p_at_5000": round(pak["5000"]["precision"], 4),
        "f1": round(cm["f1"], 4),
        "precision": round(cm["precision"], 4),
        "recall": round(cm["recall"], 4),
        "tp": cm["tp"],
        "fp": cm["fp"],
        "fn": cm["fn"],
        "alerts": cm["alerts"],
        "threshold": round(use_thr, 5),
        "budgets": budgets,
    }


def _train_indomain_xgb(X_tr, y_tr, X_va, y_va, cols: list[str], ft: list[str], num_rounds: int = 100) -> tuple[xgb.Booster, int]:
    has_c = "c" in ft
    dtr = xgb.DMatrix(X_tr, label=y_tr, feature_names=cols, feature_types=ft, enable_categorical=has_c)
    dva = xgb.DMatrix(X_va, label=y_va, feature_names=cols, feature_types=ft, enable_categorical=has_c)
    params = {
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "tree_method": "hist",
        "max_bin": 128,
        "max_depth": 6,
        "learning_rate": 0.08,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 10.0,
        "reg_lambda": 2.0,
        "nthread": 4,
        "seed": 42,
    }
    m = xgb.train(params, dtr, num_boost_round=num_rounds, evals=[(dva, "val")], early_stopping_rounds=20, verbose_eval=False)
    return m, int(m.best_iteration + 1)


def evaluate_dataset(spec: dict[str, Any], registry: dict[str, Any]) -> dict[str, Any]:
    name = spec["name"]
    d: Path = spec["dir"]
    clean_pq, feat_pq, extra_pq, meta_pq = d / "transactions.parquet", d / "features.parquet", d / "extra_features.parquet", d / "metadata.parquet"
    print(f"\n=== Evaluating {name} ===")
    profile = inspect_dataset(clean_pq, feat_pq, extra_pq, dataset_name=name, has_bank_ids=spec["has_bank_ids"], has_currencies=spec["has_currencies"])
    routing = select_strategy(profile)
    print(f"  route={routing['route']} | unseen_fmt={profile['unseen_pay_fmt_pct']}% | 1tx_send={profile['single_tx_sender_pct']}% | PSI={profile['mean_feature_psi']:.3f} | tail={profile['tail_volume_drop_flag']}")

    full_cols = registry["feature_sets"]["full_v2"]
    uni_cols = registry["feature_sets"]["universal_v2"]
    inv_cols = registry["feature_sets"]["invariant_v2"]
    te_where = f"f.ts >= TIMESTAMP '{spec['test_start']}'"
    tr_where = f"f.ts < TIMESTAMP '{spec['val_start']}'"
    va_where = f"f.ts >= TIMESTAMP '{spec['val_start']}' AND f.ts < TIMESTAMP '{spec['test_start']}'"

    def _pred(key: str, cols: list[str], X: np.ndarray) -> np.ndarray:
        info = registry["models"][key]
        b = xgb.Booster()
        b.load_model(info["path"])
        ft = ["c" if c in CAT_SET else "q" for c in cols]
        return b.predict(xgb.DMatrix(X, feature_names=cols, feature_types=ft, enable_categorical=("c" in ft)), iteration_range=(0, int(info["best_iteration"]))).astype(np.float32)

    # Zero-shot on test split
    _, X_u_te, y_te = load_v2_matrix(feat_pq, extra_pq, uni_cols, te_where)
    s_uni = _pred("universal_hi_v2", uni_cols, X_u_te)
    ano = fit_score_unsupervised_ensemble(X_u_te, uni_cols)
    del X_u_te; gc.collect()

    _, X_i_te, _ = load_v2_matrix(feat_pq, extra_pq, inv_cols, te_where)
    s_inv = _pred("universal_hi_invariant", inv_cols, X_i_te)
    del X_i_te; gc.collect()

    _, X_f_te, _ = load_v2_matrix(feat_pq, extra_pq, full_cols, te_where, CAT_SET)
    if not spec["has_bank_ids"] and "is_cross_bank" in full_cols:
        X_f_te[:, full_cols.index("is_cross_bank")] = np.nan
    if not spec["has_currencies"] and "is_cross_currency" in full_cols:
        X_f_te[:, full_cols.index("is_cross_currency")] = np.nan
    s_full = _pred("hi_full_v2", full_cols, X_f_te)
    del X_f_te; gc.collect()

    zs_full = _metrics(y_te, s_full, thr=registry["models"]["hi_full_v2"]["val_threshold"])
    zs_uni_hi = _metrics(y_te, s_uni, thr=registry["models"]["universal_hi_v2"]["val_threshold"])
    zs_uni_opt = _metrics(y_te, s_uni, thr=None)
    zs_inv_hi = _metrics(y_te, s_inv, thr=registry["models"]["universal_hi_invariant"]["val_threshold"])
    zs_inv_opt = _metrics(y_te, s_inv, thr=None)
    zs_ano = _metrics(y_te, ano["scores"], thr=None)

    print(f"  Zero-shot hi_full_v2 (53f):       PR={zs_full['pr_auc']:.5f} ({zs_full['pr_auc_lift']}x) ROC={zs_full['roc_auc']:.4f} P@100={zs_full['p_at_100']:.3f} P@1000={zs_full['p_at_1000']:.3f}")
    print(f"  Zero-shot universal_v2 (47f):     PR={zs_uni_opt['pr_auc']:.5f} ({zs_uni_opt['pr_auc_lift']}x) ROC={zs_uni_opt['roc_auc']:.4f} P@100={zs_uni_opt['p_at_100']:.3f} P@1000={zs_uni_opt['p_at_1000']:.3f}")
    print(f"  Zero-shot INVARIANT_v2 (40f):     PR={zs_inv_opt['pr_auc']:.5f} ({zs_inv_opt['pr_auc_lift']}x) ROC={zs_inv_opt['roc_auc']:.4f} P@100={zs_inv_opt['p_at_100']:.3f} P@1000={zs_inv_opt['p_at_1000']:.3f} | top1% R={zs_inv_opt['budgets']['top_1pct']['recall']:.3f}")
    print(f"  Unsupervised ensemble (0 labels): PR={zs_ano['pr_auc']:.5f} ({zs_ano['pr_auc_lift']}x) ROC={zs_ano['roc_auc']:.4f} P@100={zs_ano['p_at_100']:.3f} P@1000={zs_ano['p_at_1000']:.3f} | drop={len(ano['dropped_constant_features'])} cols")

    # In-domain chronological benchmark (universal 47f + native category/channel)
    _, X_tr, y_tr = load_v2_matrix(feat_pq, extra_pq, uni_cols, tr_where)
    _, X_va, y_va = load_v2_matrix(feat_pq, extra_pq, uni_cols, va_where)
    _, X_te_u, _ = load_v2_matrix(feat_pq, extra_pq, uni_cols, te_where)
    m_u, n_u = _train_indomain_xgb(X_tr, y_tr, X_va, y_va, uni_cols, ["q"] * len(uni_cols))
    va_pu = m_u.predict(xgb.DMatrix(X_va, feature_names=uni_cols), iteration_range=(0, n_u))
    thr_u, _ = _best_f1_threshold(y_va, va_pu)
    te_pu = m_u.predict(xgb.DMatrix(X_te_u, feature_names=uni_cols), iteration_range=(0, n_u))
    indom_u = _metrics(y_te, te_pu, thr=thr_u)

    con = connect_duckdb()
    nat_fmt = con.execute(f"SELECT dense_rank() OVER (ORDER BY pay_fmt) - 1 AS nf FROM '{meta_pq}' ORDER BY tx_id").to_arrow_table()["nf"].to_numpy().astype(np.float32).reshape(-1, 1)
    sp = con.execute(
        f"SELECT CASE WHEN ts < TIMESTAMP '{spec['val_start']}' THEN 0 WHEN ts < TIMESTAMP '{spec['test_start']}' THEN 1 ELSE 2 END AS sp FROM '{feat_pq}' ORDER BY tx_id"
    ).to_arrow_table()["sp"].to_numpy()
    con.close()
    n_cols = uni_cols + ["nat_fmt"]
    n_ft = ["q"] * len(uni_cols) + ["c"]
    m_n, n_n = _train_indomain_xgb(np.hstack([X_tr, nat_fmt[sp == 0]]), y_tr, np.hstack([X_va, nat_fmt[sp == 1]]), y_va, n_cols, n_ft)
    va_pn = m_n.predict(xgb.DMatrix(np.hstack([X_va, nat_fmt[sp == 1]]), feature_names=n_cols, feature_types=n_ft, enable_categorical=True), iteration_range=(0, n_n))
    thr_n, _ = _best_f1_threshold(y_va, va_pn)
    te_pn = m_n.predict(xgb.DMatrix(np.hstack([X_te_u, nat_fmt[sp == 2]]), feature_names=n_cols, feature_types=n_ft, enable_categorical=True), iteration_range=(0, n_n))
    indom_n = _metrics(y_te, te_pn, thr=thr_n)
    print(f"  In-domain u47:                    PR={indom_u['pr_auc']:.5f} ({indom_u['pr_auc_lift']}x) ROC={indom_u['roc_auc']:.4f} F1={indom_u['f1']:.4f}")
    print(f"  In-domain native (u47+cat/ch):    PR={indom_n['pr_auc']:.5f} ({indom_n['pr_auc_lift']}x) ROC={indom_n['roc_auc']:.4f} F1={indom_n['f1']:.4f}")
    gm = m_n.get_score(importance_type="gain")
    gtot = sum(gm.values()) or 1.0
    top_nat = sorted([{"feature": f, "gain_share": round(gm.get(f, 0.0) / gtot, 4)} for f in n_cols], key=lambda r: -r["gain_share"])[:8]

    # Extra check on FinFraud 5M: test its OWN precomputed native scores!
    finfraud_native_check = None
    if name == "FinFraud5M":
        con = connect_duckdb()
        tbl = con.execute(
            f"""
            SELECT raw_label, nat_tslt, nat_spend_dev, nat_vel, nat_geo
            FROM '{d / "native_signal.parquet"}'
            ORDER BY rn
            """
        ).to_arrow_table()
        con.close()
        rl = tbl["raw_label"].to_numpy().astype(np.int8)
        X_nat_only = np.column_stack([tbl[c].to_numpy().astype(np.float32) for c in ("nat_tslt", "nat_spend_dev", "nat_vel", "nat_geo")])
        mn2, nn2 = _train_indomain_xgb(X_nat_only[:3_000_000], rl[:3_000_000], X_nat_only[3_000_000:4_000_000], rl[3_000_000:4_000_000], ["tslt", "spend_dev", "vel", "geo"], ["q"] * 4, num_rounds=60)
        p2 = mn2.predict(xgb.DMatrix(X_nat_only[4_000_000:], feature_names=["tslt", "spend_dev", "vel", "geo"]), iteration_range=(0, nn2))
        finfraud_native_check = {"pr_auc": round(float(average_precision_score(rl[4_000_000:], p2)), 5), "roc_auc": round(float(roc_auc_score(rl[4_000_000:], p2)), 5), "prevalence": round(float(rl[4_000_000:].mean()), 5)}
        print(f"  FinFraud5M native-scores-only check: {finfraud_native_check}")

    del X_tr, X_va, X_te_u; gc.collect()
    return {
        "schema_match_vs_hi": spec["schema_match_vs_hi"],
        "notes": spec["notes"],
        "profile": profile,
        "routing": routing,
        "dropped_constant_cols_in_anomaly": ano["dropped_constant_features"],
        "active_cols_in_anomaly": len(ano["active_features"]),
        "zero_shot": {
            "hi_full_v2_53f": zs_full,
            "universal_hi_v2_47f_at_hi_thr": zs_uni_hi,
            "universal_hi_v2_47f_oracle": zs_uni_opt,
            "invariant_hi_v2_40f_at_hi_thr": zs_inv_hi,
            "invariant_hi_v2_40f_oracle": zs_inv_opt,
            "unsupervised_ensemble": zs_ano,
        },
        "in_domain": {
            "universal_47f": indom_u,
            "native_48f": indom_n,
            "native_top_features": top_nat,
            "finfraud_precomputed_scores_test": finfraud_native_check,
        },
    }


def main() -> None:
    registry = json.loads(MODEL_REGISTRY_JSON.read_text(encoding="utf-8"))
    specs = [adapt_banksim(), adapt_sparkov(), adapt_finfraud()]
    results = {s["name"]: evaluate_dataset(s, registry) for s in specs}
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {REPORT_PATH}")


if __name__ == "__main__":
    main()
