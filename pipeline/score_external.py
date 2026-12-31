"""Universal external-dataset adapter, readiness checker, routed scorer, and optional native trainer.

Ready to test any new AML/fraud CSV (labeled or unlabeled, up to 3 GB) using a flexible
JSON column map so the next validation datasets (and future web uploads) run through
the exact same causal feature extractor, drift detector, and model router.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

from pipeline.adapter import CURRENCY_ALIASES, FORMAT_ALIASES, _sql_case_ci, _sql_fx_case
from pipeline.anomaly import blend_rank_scores, fit_score_unsupervised_ensemble
from pipeline.config import (
    ARTIFACTS_DIR,
    CATEGORICAL_FEATURES,
    CURRENCIES,
    MODEL_REGISTRY_JSON,
    PAYMENT_FORMATS,
    PROCESSED_DIR,
)
from pipeline.features import build_features
from pipeline.features_v2 import build_extra_features
from pipeline.ingest import connect_duckdb
from pipeline.router import inspect_dataset, load_v2_matrix, rank_budget_alerts, select_strategy
from pipeline.train import _best_f1_threshold, _confusion_at, _precision_recall_at_k

CAT_SET = set(CATEGORICAL_FEATURES)


def _quote_col(col: str) -> str:
    return '"' + col.replace('"', '""') + '"'


def adapt_generic_csv(csv_path: Path, out_dir: Path, col_map: dict[str, Any]) -> dict[str, Any]:
    """Adapt any CSV matching ``col_map`` into canonical Parquet + v1/v2 causal features."""
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_pq = out_dir / "transactions.parquet"
    accounts_pq = out_dir / "accounts.parquet"
    feat_pq = out_dir / "features.parquet"
    extra_pq = out_dir / "extra_features.parquet"
    meta_pq = out_dir / "metadata.parquet"

    t0 = perf_counter()
    con = connect_duckdb()

    # Build timestamp expression (supports single timestamp, split date+time, or integer step hours).
    if "ts" in col_map:
        ts_expr = f"TRY_CAST({_quote_col(col_map['ts'])} AS TIMESTAMP)"
    elif "date" in col_map and "time" in col_map:
        ts_expr = f"TRY_CAST(CAST({_quote_col(col_map['date'])} AS VARCHAR) || ' ' || CAST({_quote_col(col_map['time'])} AS VARCHAR) AS TIMESTAMP)"
    elif "step_hours" in col_map:
        ts_expr = f"TIMESTAMP '2022-09-01 00:00:00' + CAST({_quote_col(col_map['step_hours'])} AS BIGINT) * INTERVAL 1 HOUR"
    elif "step_seconds" in col_map:
        ts_expr = f"TIMESTAMP '2022-09-01 00:00:00' + CAST({_quote_col(col_map['step_seconds'])} AS BIGINT) * INTERVAL 1 SECOND"
    else:
        raise ValueError("col_map must specify 'ts', ('date'+'time'), 'step_hours', or 'step_seconds'")

    from_acct_expr = f"trim(CAST({_quote_col(col_map['from_acct'])} AS VARCHAR))"
    to_acct_expr = f"trim(CAST({_quote_col(col_map['to_acct'])} AS VARCHAR))"
    amt_expr = f"TRY_CAST({_quote_col(col_map['amt_paid'])} AS DOUBLE)"
    amt_recv_expr = f"TRY_CAST({_quote_col(col_map['amt_recv'])} AS DOUBLE)" if col_map.get("amt_recv") else amt_expr
    has_banks = bool(col_map.get("from_bank") and col_map.get("to_bank"))
    from_bank_expr = f"trim(CAST({_quote_col(col_map['from_bank'])} AS VARCHAR))" if has_banks else "'UNK'"
    to_bank_expr = f"trim(CAST({_quote_col(col_map['to_bank'])} AS VARCHAR))" if has_banks else "'UNK'"
    has_curr = bool(col_map.get("pay_curr"))
    pay_curr_expr = f"trim(CAST({_quote_col(col_map['pay_curr'])} AS VARCHAR))" if has_curr else "'UNK'"
    recv_curr_expr = (
        f"trim(CAST({_quote_col(col_map['recv_curr'])} AS VARCHAR))"
        if col_map.get("recv_curr")
        else pay_curr_expr
    )
    has_fmt = bool(col_map.get("pay_fmt"))
    pay_fmt_expr = f"trim(CAST({_quote_col(col_map['pay_fmt'])} AS VARCHAR))" if has_fmt else "'UNK'"
    has_label = bool(col_map.get("label"))
    label_expr = f"TRY_CAST({_quote_col(col_map['label'])} AS TINYINT)" if has_label else "CAST(-1 AS TINYINT)"
    label_filter = f"AND {label_expr} IN (0, 1)" if has_label else ""
    fx_expr = _sql_fx_case("d.pay_curr") if has_curr else str(float(col_map.get("units_per_usd", 1.0)))

    # Handle IBM duplicate 'Account' header only via explicit header option when requested.
    read_opts = "header=true, sample_size=100000"
    con.execute(
        f"""
        CREATE TEMP TABLE staged AS
        SELECT DISTINCT
            {ts_expr} AS ts,
            {from_acct_expr} AS from_acct,
            {to_acct_expr} AS to_acct,
            {from_bank_expr} AS from_bank,
            {to_bank_expr} AS to_bank,
            {amt_expr} AS amt_paid,
            {amt_recv_expr} AS amt_recv,
            {pay_curr_expr} AS pay_curr,
            {recv_curr_expr} AS recv_curr,
            {pay_fmt_expr} AS pay_fmt,
            {label_expr} AS label
        FROM read_csv_auto('{csv_path}', {read_opts})
        WHERE {ts_expr} IS NOT NULL
          AND {from_acct_expr} IS NOT NULL AND {from_acct_expr} != ''
          AND {to_acct_expr} IS NOT NULL AND {to_acct_expr} != ''
          AND {amt_expr} IS NOT NULL AND {amt_expr} >= 0
          {label_filter}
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
    pf_id = _sql_case_ci("d.pay_fmt", FORMAT_ALIASES, PAYMENT_FORMATS) if has_fmt else "CAST(-1 AS TINYINT)"
    pc_id = _sql_case_ci("d.pay_curr", CURRENCY_ALIASES, CURRENCIES) if has_curr else "CAST(-1 AS TINYINT)"
    rc_id = _sql_case_ci("d.recv_curr", CURRENCY_ALIASES, CURRENCIES) if has_curr else "CAST(-1 AS TINYINT)"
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
            d.amt_recv,
            d.pay_curr,
            d.recv_curr,
            d.pay_fmt,
            d.amt_paid / ({fx_expr}) AS amt_usd,
            d.amt_recv / ({fx_expr}) AS amt_recv_usd,
            {pf_id} AS pay_fmt_id,
            {pc_id} AS pay_curr_id,
            {rc_id} AS recv_curr_id,
            d.label
        FROM staged d
        JOIN '{accounts_pq}' s ON d.from_acct = s.account_key
        JOIN '{accounts_pq}' r ON d.to_acct = r.account_key
        """
    )
    con.execute(f"COPY (SELECT * FROM numbered ORDER BY tx_id) TO '{clean_pq}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 500000)")
    con.execute(f"COPY (SELECT tx_id, pay_fmt, pay_curr, recv_curr, from_bank, to_bank, label FROM numbered ORDER BY tx_id) TO '{meta_pq}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    n_rows = int(con.execute(f"SELECT count(*) FROM '{clean_pq}'").fetchone()[0])
    con.close()
    print(f"[score_external] Adapted {n_rows:,} rows in {perf_counter() - t0:.1f}s")

    build_features(clean_parquet=clean_pq, features_parquet=feat_pq, work_dir=out_dir / "_tmp_v1")
    build_extra_features(clean_parquet=clean_pq, base_features_parquet=feat_pq, extra_parquet=extra_pq, work_dir=out_dir / "_tmp_v2")
    return {"rows": n_rows, "has_bank_ids": has_banks, "has_currencies": has_curr, "has_labels": has_label}


def _eval_scores(y: np.ndarray, scores: np.ndarray, thr: float | None = None) -> dict[str, Any]:
    prev = float(np.mean(y))
    ap = float(average_precision_score(y, scores)) if 0 < prev < 1 else 0.0
    roc = float(roc_auc_score(y, scores)) if 0 < prev < 1 else 0.0
    use_thr = thr if thr is not None else _best_f1_threshold(y, scores)[0]
    cm = _confusion_at(y, scores, use_thr)
    pak = _precision_recall_at_k(y, scores, (100, 500, 1000, 5000))
    budgets = {}
    for pct in (0.1, 0.25, 0.5, 1.0):
        mask = rank_budget_alerts(scores, top_pct=pct)
        tp = int(np.count_nonzero(mask & (y == 1)))
        al = int(mask.sum())
        pos = int(y.sum())
        budgets[f"top_{pct:g}pct"] = {"alerts": al, "tp": tp, "precision": round(tp / al, 4) if al else 0.0, "recall": round(tp / pos, 4) if pos else 0.0}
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
        "p_at_5000": round(pak["5000"]["precision"], 4),
        "f1": round(cm["f1"], 4),
        "precision": round(cm["precision"], 4),
        "recall": round(cm["recall"], 4),
        "threshold": round(use_thr, 5),
        "budgets": budgets,
    }


def score_and_report(name: str, data_dir: Path, has_bank_ids: bool = True, has_currencies: bool = True, top_pct: float = 0.5) -> dict[str, Any]:
    """Run readiness check, deterministic router, scoring, optional labeled eval, and save report."""
    registry = json.loads(MODEL_REGISTRY_JSON.read_text(encoding="utf-8"))
    clean_pq = data_dir / "transactions.parquet"
    feat_pq = data_dir / "features.parquet"
    extra_pq = data_dir / "extra_features.parquet"
    profile = inspect_dataset(clean_pq, feat_pq, extra_pq, dataset_name=name, has_bank_ids=has_bank_ids, has_currencies=has_currencies)
    routing = select_strategy(profile)

    full_cols = registry["feature_sets"]["full_v2"]
    uni_cols = registry["feature_sets"]["universal_v2"]
    inv_cols = registry["feature_sets"]["invariant_v2"]

    def _run_model(key: str, cols: list[str], X: np.ndarray) -> np.ndarray:
        info = registry["models"][key]
        b = xgb.Booster()
        b.load_model(info["path"])
        ft = ["c" if c in CAT_SET else "q" for c in cols]
        dm = xgb.DMatrix(X, feature_names=cols, feature_types=ft, enable_categorical=("c" in ft))
        return b.predict(dm, iteration_range=(0, int(info["best_iteration"]))).astype(np.float32)

    # Evaluate on the final chronological 20% slice if labeled, otherwise score all rows!
    where_sql = "1=1"
    if profile["has_labels"]:
        con = connect_duckdb()
        cut = con.execute(f"SELECT quantile_disc(ts, 0.80) FROM '{clean_pq}'").fetchone()[0]
        con.close()
        where_sql = f"f.ts >= TIMESTAMP '{cut}'"

    tx_ids, X_uni, y = load_v2_matrix(feat_pq, extra_pq, uni_cols, where_sql)
    uni_scores = _run_model("universal_hi_v2", uni_cols, X_uni)
    ano = fit_score_unsupervised_ensemble(X_uni, uni_cols)
    hyb_scores = blend_rank_scores(uni_scores, ano["scores"], supervised_weight=0.80)
    del X_uni; gc.collect()

    _, X_inv, _ = load_v2_matrix(feat_pq, extra_pq, inv_cols, where_sql)
    inv_scores = _run_model("universal_hi_invariant", inv_cols, X_inv)
    del X_inv; gc.collect()

    _, X_full, _ = load_v2_matrix(feat_pq, extra_pq, full_cols, where_sql, CAT_SET)
    if not has_bank_ids and "is_cross_bank" in full_cols:
        X_full[:, full_cols.index("is_cross_bank")] = np.nan
    if not has_currencies and "is_cross_currency" in full_cols:
        X_full[:, full_cols.index("is_cross_currency")] = np.nan
    full_scores = _run_model("hi_full_v2", full_cols, X_full)
    del X_full; gc.collect()

    if routing["route"] == "full_hi_with_specialists":
        chosen = full_scores
    elif routing["route"] == "universal_invariant_transfer":
        chosen = inv_scores
    else:
        chosen = ano["scores"]

    alert_mask = rank_budget_alerts(chosen, top_pct=top_pct)
    alerts_out = data_dir / "routed_alerts.parquet"
    anomaly_out = data_dir / "anomaly_lane_alerts.parquet"
    con = connect_duckdb()
    import pandas as pd
    df_a = pd.DataFrame({"tx_id": tx_ids[alert_mask], "risk_score": chosen[alert_mask]})
    con.register("a_tmp", df_a)
    con.execute(
        f"""
        COPY (
            SELECT a.tx_id, t.ts, t.from_bank, t.to_bank, t.amt_usd, t.pay_fmt, t.label, a.risk_score
            FROM a_tmp a JOIN '{clean_pq}' t ON a.tx_id = t.tx_id
            ORDER BY a.risk_score DESC
        ) TO '{alerts_out}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    ano_mask = rank_budget_alerts(ano["scores"], top_pct=min(top_pct, 0.25))
    df_an = pd.DataFrame({"tx_id": tx_ids[ano_mask], "anomaly_score": ano["scores"][ano_mask]})
    con.register("an_tmp", df_an)
    con.execute(
        f"""
        COPY (
            SELECT a.tx_id, t.ts, t.from_bank, t.to_bank, t.amt_usd, t.pay_fmt, t.label, a.anomaly_score
            FROM an_tmp a JOIN '{clean_pq}' t ON a.tx_id = t.tx_id
            ORDER BY a.anomaly_score DESC
        ) TO '{anomaly_out}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    con.close()

    report: dict[str, Any] = {
        "dataset": name,
        "profile": profile,
        "routing": routing,
        "eval_where": where_sql,
        "alerts_saved": str(alerts_out),
        "anomaly_lane_saved": str(anomaly_out),
        "dropped_constant_features": ano["dropped_constant_features"],
        "alert_count": int(alert_mask.sum()),
    }
    if profile["has_labels"] and y.sum() > 0:
        report["metrics_zero_shot"] = {
            "routed_chosen": _eval_scores(y, chosen),
            "hi_full_v2_53f": _eval_scores(y, full_scores, thr=registry["models"]["hi_full_v2"]["val_threshold"]),
            "universal_hi_v2_47f": _eval_scores(y, uni_scores),
            "invariant_hi_v2_40f": _eval_scores(y, inv_scores),
            "unsupervised_ensemble": _eval_scores(y, ano["scores"]),
            "hybrid_80_20_diagnostic": _eval_scores(y, hyb_scores),
        }

    out_json = ARTIFACTS_DIR / "v2" / "metrics" / f"external_{name}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[score_external] {name} -> route={routing['route']} | saved {out_json}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--csv", type=Path, help="Raw CSV path to adapt and score")
    parser.add_argument("--map-json", type=Path, help="JSON column mapping file for --csv")
    parser.add_argument("--data-dir", type=Path, help="Already-adapted processed directory (skip adapt)")
    parser.add_argument("--top-pct", type=float, default=0.5)
    args = parser.parse_args()

    data_dir = args.data_dir or (PROCESSED_DIR / "external" / args.name)
    hb, hc = True, True
    if args.csv:
        if not args.map_json:
            raise ValueError("--map-json is required when passing --csv")
        col_map = json.loads(args.map_json.read_text(encoding="utf-8"))
        info = adapt_generic_csv(args.csv, data_dir, col_map)
        hb, hc = info["has_bank_ids"], info["has_currencies"]
    score_and_report(args.name, data_dir, has_bank_ids=hb, has_currencies=hc, top_pct=args.top_pct)


if __name__ == "__main__":
    main()
