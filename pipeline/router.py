"""Automated dataset readiness checker, drift detector, model router, and budget alerter.

Designed to run identically on external benchmark datasets and future 3 GB user CSV uploads
(both unlabeled and labeled) without ever inspecting target labels to choose a route.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from pipeline.config import HI_TRAIN_STATS_JSON, UNIVERSAL_FEATURES_V2
from pipeline.ingest import connect_duckdb

# Numeric universal features used to estimate unsupervised distribution shift vs HI-Medium train.
DRIFT_CHECK_FEATURES = [
    "log_amt_usd",
    "sender_tx_24h",
    "recv_tx_24h",
    "sender_secs_prev_tx",
    "recv_secs_prev_tx",
    "pair_prior_tx",
    "is_reciprocal_prior",
    "sender_burst_1h_to_24h",
    "recv_burst_1h_to_24h",
    "recv_unique_senders_ratio",
]


def compute_hi_reference_stats(
    features_parquet: Path,
    extra_parquet: Path,
    where_sql: str,
    out_json: Path = HI_TRAIN_STATS_JSON,
    sample_rows: int = 500_000,
) -> dict[str, Any]:
    """Compute unsupervised reference quantiles from HI-Medium train only for drift checks."""
    out_json.parent.mkdir(parents=True, exist_ok=True)
    cols_base = [c for c in DRIFT_CHECK_FEATURES if not c.endswith(("_burst_1h_to_24h", "_senders_ratio"))]
    cols_ext = [c for c in DRIFT_CHECK_FEATURES if c not in cols_base]
    sel = ", ".join([f"f.{c}" for c in cols_base] + [f"e.{c}" for c in cols_ext])

    con = connect_duckdb()
    tbl = con.execute(
        f"""
        SELECT {sel}
        FROM '{features_parquet}' f
        JOIN '{extra_parquet}' e ON f.tx_id = e.tx_id
        WHERE {where_sql}
        USING SAMPLE reservoir({sample_rows} ROWS) REPEATABLE (42)
        """
    ).to_arrow_table()
    con.close()

    stats: dict[str, Any] = {"sample_rows": int(tbl.num_rows), "features": {}}
    for col in DRIFT_CHECK_FEATURES:
        arr = tbl[col].to_numpy().astype(np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            continue
        edges = np.quantile(arr, [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
        stats["features"][col] = {
            "mean": round(float(arr.mean()), 6),
            "std": round(float(arr.std()), 6),
            "q10": round(float(edges[1]), 6),
            "q25": round(float(edges[2]), 6),
            "q50": round(float(edges[3]), 6),
            "q75": round(float(edges[4]), 6),
            "q90": round(float(edges[5]), 6),
            "edges": [round(float(x), 6) for x in edges],
        }
    out_json.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def _compute_feature_shift_psi(
    con,
    features_parquet: Path,
    extra_parquet: Path,
    ref_stats: dict[str, Any],
    sample_rows: int = 250_000,
) -> tuple[float, dict[str, float]]:
    """Compute approximate Population Stability Index (PSI) across key universal features."""
    ref_feats = ref_stats.get("features", {})
    if not ref_feats:
        return 0.0, {}

    cols_in_base = set(
        con.execute(f"SELECT column_name FROM (DESCRIBE SELECT * FROM '{features_parquet}')").df()["column_name"].tolist()
    )
    sel_parts = []
    used_cols = []
    for c in DRIFT_CHECK_FEATURES:
        if c not in ref_feats:
            continue
        sel_parts.append(f"f.{c}" if c in cols_in_base else f"e.{c}")
        used_cols.append(c)
    if not sel_parts:
        return 0.0, {}

    tbl = con.execute(
        f"""
        SELECT {', '.join(sel_parts)}
        FROM '{features_parquet}' f
        JOIN '{extra_parquet}' e ON f.tx_id = e.tx_id
        USING SAMPLE reservoir({sample_rows} ROWS) REPEATABLE (42)
        """
    ).to_arrow_table()

    # Expected bin mass for quantile cuts [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0].
    expected = np.array([0.10, 0.15, 0.25, 0.25, 0.15, 0.10], dtype=np.float64)
    eps = 1e-4
    per_col: dict[str, float] = {}
    for c in used_cols:
        arr = tbl[c].to_numpy().astype(np.float64)
        arr = arr[np.isfinite(arr)]
        edges = np.array(ref_feats[c]["edges"], dtype=np.float64)
        inner = np.unique(edges[1:-1])
        if arr.size == 0 or inner.size < 2:
            per_col[c] = 0.0
            continue
        counts = np.bincount(np.searchsorted(inner, arr, side="right"), minlength=inner.size + 1).astype(np.float64)
        actual = np.clip(counts / counts.sum(), eps, 1.0)
        # Re-normalize expected mass when duplicate quantile edges collapse bins (e.g. binary/zero-inflated features).
        if inner.size == 5:
            exp_bin = expected
        else:
            probs = np.array([0.1, 0.25, 0.5, 0.75, 0.9], dtype=np.float64)
            edge_inner = edges[1:-1]
            kept = [probs[max(0, int(np.searchsorted(edge_inner, v, side="right")) - 1)] for v in inner]
            bnd = np.r_[0.0, kept, 1.0]
            exp_bin = np.clip(np.diff(bnd), eps, 1.0)
            exp_bin = exp_bin / exp_bin.sum()
        psi = float(np.sum((actual - exp_bin) * np.log(actual / exp_bin)))
        per_col[c] = round(psi, 4)

    mean_psi = float(np.mean(list(per_col.values()))) if per_col else 0.0
    return round(mean_psi, 4), per_col


def inspect_dataset(
    clean_parquet: Path,
    features_parquet: Path,
    extra_parquet: Path,
    dataset_name: str = "dataset",
    ref_stats_path: Path = HI_TRAIN_STATS_JSON,
    has_bank_ids: bool = True,
    has_currencies: bool = True,
) -> dict[str, Any]:
    """Run strictly unsupervised schema, sparsity, tail-drift, and PSI diagnostics."""
    con = connect_duckdb()
    basic = con.execute(
        f"""
        SELECT
            count(*) AS rows,
            count(*) FILTER (WHERE pay_fmt_id = -1) * 1.0 / count(*) AS unseen_pay_fmt_ratio,
            count(*) FILTER (WHERE pay_curr_id = -1) * 1.0 / count(*) AS unseen_pay_curr_ratio,
            count(*) FILTER (WHERE recv_curr_id = -1) * 1.0 / count(*) AS unseen_recv_curr_ratio,
            count(*) FILTER (WHERE from_bank != to_bank) * 1.0 / count(*) AS cross_bank_ratio,
            count(*) FILTER (WHERE pay_curr_id != recv_curr_id) * 1.0 / count(*) AS cross_curr_ratio,
            count(*) FILTER (WHERE sender_id = receiver_id) * 1.0 / count(*) AS self_transfer_ratio,
            median(amt_usd) AS median_amt_usd,
            quantile_cont(amt_usd, 0.95) AS p95_amt_usd,
            count(DISTINCT label) AS n_distinct_labels,
            min(ts) AS min_ts,
            max(ts) AS max_ts
        FROM '{clean_parquet}'
        """
    ).fetchone()

    repeat = con.execute(
        f"""
        WITH s AS (SELECT sender_id, count(*) AS c FROM '{clean_parquet}' GROUP BY 1),
             r AS (SELECT receiver_id, count(*) AS c FROM '{clean_parquet}' GROUP BY 1),
             ov AS (SELECT count(*) AS n FROM s JOIN r ON s.sender_id = r.receiver_id)
        SELECT
            (SELECT count(*) FILTER (WHERE c = 1) * 1.0 / count(*) FROM s) AS single_tx_sender_ratio,
            (SELECT count(*) FILTER (WHERE c = 1) * 1.0 / count(*) FROM r) AS single_tx_recv_ratio,
            (SELECT avg(c) FROM s) AS avg_tx_per_sender,
            (SELECT avg(c) FROM r) AS avg_tx_per_recv,
            (SELECT ov.n * 1.0 / GREATEST((SELECT count(*) FROM s), 1) FROM ov) AS sender_recv_overlap_ratio
        """
    ).fetchone()

    recip = con.execute(
        f"""
        SELECT avg(is_reciprocal_prior) FROM '{features_parquet}'
        """
    ).fetchone()[0]

    # Daily volume drop / end-of-simulation tail detector (unsupervised!).
    daily = con.execute(
        f"""
        SELECT CAST(ts AS DATE) AS d, count(*) AS n
        FROM '{clean_parquet}'
        GROUP BY 1 ORDER BY 1
        """
    ).fetchall()
    counts = np.array([row[1] for row in daily], dtype=np.float64)
    med_daily = float(np.median(counts)) if counts.size else 0.0
    low_tail_days = 0
    tail_start_date: str | None = None
    if counts.size >= 4 and med_daily > 0:
        for i in range(counts.size - 1, -1, -1):
            if counts[i] < 0.15 * med_daily:
                low_tail_days += 1
                tail_start_date = str(daily[i][0])
            else:
                break
    # Also detect sharp late-window decline (e.g. PaySim last 20% of days < 35% of median).
    last_quarter_ratio = (
        float(counts[int(counts.size * 0.8) :].mean() / med_daily) if counts.size >= 5 and med_daily > 0 else 1.0
    )

    ref_stats = json.loads(ref_stats_path.read_text(encoding="utf-8")) if ref_stats_path.is_file() else {}
    mean_psi, per_col_psi = _compute_feature_shift_psi(con, features_parquet, extra_parquet, ref_stats)
    con.close()

    unseen_fmt_pct = round(float(basic[1]) * 100.0, 2)
    unseen_pcurr_pct = round(float(basic[2]) * 100.0, 2)
    unseen_rcurr_pct = round(float(basic[3]) * 100.0, 2)
    single_sender_pct = round(float(repeat[0]) * 100.0, 2)
    single_recv_pct = round(float(repeat[1]) * 100.0, 2)
    sender_recv_overlap_pct = round(float(repeat[4] or 0.0) * 100.0, 2)

    return {
        "dataset": dataset_name,
        "rows": int(basic[0]),
        "has_labels": int(basic[9]) >= 2,
        "min_ts": str(basic[10]),
        "max_ts": str(basic[11]),
        "num_days": int(len(daily)),
        "median_daily_tx": round(med_daily, 1),
        "tail_volume_drop_flag": low_tail_days >= 1 or last_quarter_ratio < 0.35,
        "tail_drop_start_date": tail_start_date,
        "last_20pct_volume_vs_median": round(last_quarter_ratio, 3),
        "has_bank_ids": has_bank_ids,
        "has_currencies": has_currencies,
        "unseen_pay_fmt_pct": unseen_fmt_pct,
        "unseen_pay_curr_pct": unseen_pcurr_pct,
        "unseen_recv_curr_pct": unseen_rcurr_pct,
        "cross_bank_pct": round(float(basic[4]) * 100.0, 2),
        "cross_curr_pct": round(float(basic[5]) * 100.0, 2),
        "self_transfer_pct": round(float(basic[6]) * 100.0, 2),
        "reciprocal_pct": round(float(recip or 0.0) * 100.0, 2),
        "median_amt_usd": round(float(basic[7] or 0.0), 2),
        "p95_amt_usd": round(float(basic[8] or 0.0), 2),
        "single_tx_sender_pct": single_sender_pct,
        "single_tx_recv_pct": single_recv_pct,
        "sender_recv_overlap_pct": sender_recv_overlap_pct,
        "avg_tx_per_sender": round(float(repeat[2] or 0.0), 2),
        "avg_tx_per_recv": round(float(repeat[3] or 0.0), 2),
        "mean_feature_psi": mean_psi,
        "feature_psi": per_col_psi,
    }


def select_strategy(profile: dict[str, Any]) -> dict[str, Any]:
    """Deterministic, label-free model router based on schema match, sparsity, and drift."""
    warnings: list[str] = []
    reasons: list[str] = []

    if profile["tail_volume_drop_flag"]:
        warnings.append(
            f"End-of-window volume collapse detected (last 20% daily vol={profile['last_20pct_volume_vs_median']}× median"
            + (f", tail from {profile['tail_drop_start_date']}" if profile.get("tail_drop_start_date") else "")
            + "). Report tail period separately from normal traffic."
        )
    if profile["mean_feature_psi"] >= 0.50:
        warnings.append(
            f"High distribution drift vs HI-Medium train (mean PSI={profile['mean_feature_psi']:.2f}). "
            "Treat scores as relative risk ranks, not calibrated probabilities."
        )
    if not profile["has_bank_ids"]:
        warnings.append("No bank IDs provided; cross-bank feature excluded.")
    if not profile["has_currencies"]:
        warnings.append("No currencies provided; FX normalization & cross-currency excluded.")

    # Route 1: Sparse / one-time senders (like PaySim) -> supervised sender-history models collapse!
    if profile["single_tx_sender_pct"] >= 75.0:
        reasons.append(
            f"{profile['single_tx_sender_pct']:.1f}% of senders appear only once, disabling sender/pair history."
        )
        warnings.append(
            "Supervised HI-Medium models transfer below random on single-tx senders (ROC < 0.5 in PaySim test). "
            "Provide labels to train an in-domain native model for strong precision/recall."
        )
        return {
            "route": "sparse_anomaly_fallback",
            "primary_model": "unsupervised_ensemble",
            "fallback_model": "in_domain_native_if_labeled",
            "alert_mode": "rank_budget",
            "recommended_top_pct": 0.5,
            "use_calibrated_prob": False,
            "reasons": reasons,
            "warnings": warnings,
        }

    # Route 2: Bipartite graph (e.g. customer->merchant like BankSim/Sparkov) or severe drift (PSI >= 1.5).
    # In bipartite graphs senders never receive funds, disabling all inflow/2-hop/pass-through AML features.
    # Across BankSim, Sparkov, PaySim, and FinFraud5M, active-feature anomaly beat blind supervised transfer.
    overlap_pct = float(profile.get("sender_recv_overlap_pct", 100.0))
    if overlap_pct < 5.0 or profile["mean_feature_psi"] >= 1.5:
        if overlap_pct < 5.0:
            reasons.append(
                f"Bipartite/one-way graph ({overlap_pct:.1f}% of senders also receive funds) — "
                "inflow, 2-hop pass-through, and reciprocity AML motifs do not exist here."
            )
        if profile["mean_feature_psi"] >= 1.5:
            reasons.append(
                f"Severe feature drift vs HI-Medium AML train (mean PSI={profile['mean_feature_psi']:.2f} >= 1.50)."
            )
        warnings.append(
            "AML layering transfer models degraded on bipartite/severely drifted datasets (e.g. Sparkov, BankSim). "
            "Routed to active-feature unsupervised ensemble; supply labels to train a native in-domain model for peak accuracy."
        )
        return {
            "route": "bipartite_or_high_drift_anomaly",
            "primary_model": "unsupervised_ensemble",
            "optional_separate_lanes": ["universal_hi_invariant", "in_domain_native_if_labeled"],
            "alert_mode": "rank_budget",
            "recommended_top_pct": 0.5,
            "use_calibrated_prob": False,
            "reasons": reasons,
            "warnings": warnings,
        }

    # Route 3: IBM-compatible schema + repeating entities + low drift -> Full 53f + Specialists.
    ibm_compatible = (
        profile["has_bank_ids"]
        and profile["has_currencies"]
        and profile["unseen_pay_fmt_pct"] < 5.0
        and profile["unseen_pay_curr_pct"] < 5.0
        and profile["unseen_recv_curr_pct"] < 5.0
    )
    if ibm_compatible and profile["mean_feature_psi"] < 1.0:
        reasons.append(
            f"Schema matches HI-Medium ({profile['unseen_pay_fmt_pct']:.1f}% unseen formats, "
            f"avg {profile['avg_tx_per_sender']:.1f} tx/sender, PSI={profile['mean_feature_psi']:.2f})."
        )
        return {
            "route": "full_hi_with_specialists",
            "primary_model": "hi_full_v2",
            "optional_separate_lanes": ["hi_non_ach_v2"],
            "alert_mode": "calibrated_threshold_or_budget",
            "recommended_top_pct": 0.1,
            "use_calibrated_prob": profile["mean_feature_psi"] < 0.50,
            "reasons": reasons,
            "warnings": warnings,
        }

    # Route 3: Different schema or high drift, repeating entities (like SAML-D) -> Invariant 40f primary.
    # Empirical finding: stripping 7 simulator-sensitive features boosted SAML-D PR-AUC 0.262 -> 0.368,
    # whereas uniform 80/20 IF rank-blending diluted top-tail precision (0.368 -> 0.101).
    reasons.append(
        f"Schema mismatch ({profile['unseen_pay_fmt_pct']:.1f}% unseen formats, PSI={profile['mean_feature_psi']:.2f}) "
        f"with repeating entities (avg {profile['avg_tx_per_sender']:.1f} tx/sender)."
    )
    warnings.append(
        "Routed to de-shortcutted Invariant 40f model (drops 6 schema-specific + 7 simulator-sensitive features). "
        "Anomaly ensemble kept in a separate lane so it never dilutes top-ranked alerts."
    )
    return {
        "route": "universal_invariant_transfer",
        "primary_model": "universal_hi_invariant",
        "optional_separate_lanes": ["unsupervised_ensemble"],
        "alert_mode": "rank_budget",
        "recommended_top_pct": 0.25,
        "use_calibrated_prob": False,
        "reasons": reasons,
        "warnings": warnings,
    }


def rank_budget_alerts(scores: np.ndarray, top_k: int | None = None, top_pct: float | None = None) -> np.ndarray:
    """Return boolean alert mask selecting the top-k or top-pct highest-risk transactions."""
    n = scores.size
    if n == 0:
        return np.zeros(0, dtype=bool)
    if top_k is None:
        pct = 0.1 if top_pct is None else float(top_pct)
        top_k = max(1, int(round(n * pct / 100.0)))
    k = min(max(1, int(top_k)), n)
    # Partition gives exact top-k threshold in O(n).
    thr = np.partition(scores, n - k)[n - k]
    mask = scores >= thr
    # If ties exceed k slightly, break cleanly by position for exact budget compliance.
    if mask.sum() > k:
        order = np.argsort(-scores, kind="mergesort")[:k]
        mask = np.zeros(n, dtype=bool)
        mask[order] = True
    return mask


def load_v2_matrix(
    features_parquet: Path,
    extra_parquet: Path,
    cols: list[str],
    where_sql: str = "1=1",
    categorical_cols: set[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load merged v1 + v2 causal features into contiguous float32 matrix aligned on tx_id."""
    con = connect_duckdb()
    base_cols = set(
        con.execute(f"SELECT column_name FROM (DESCRIBE SELECT * FROM '{features_parquet}')").df()["column_name"].tolist()
    )
    sel_cols = ", ".join(f"f.{c}" if c in base_cols else f"e.{c}" for c in cols)
    tbl = con.execute(
        f"""
        SELECT f.tx_id, f.label, {sel_cols}
        FROM '{features_parquet}' f
        JOIN '{extra_parquet}' e ON f.tx_id = e.tx_id
        WHERE {where_sql}
        ORDER BY f.tx_id
        """
    ).to_arrow_table()
    con.close()

    tx_ids = tbl["tx_id"].to_numpy()
    y = tbl["label"].to_numpy().astype(np.int8)
    X = np.empty((len(y), len(cols)), dtype=np.float32)
    cats = categorical_cols or set()
    for i, c in enumerate(cols):
        arr = tbl[c].to_numpy().astype(np.float32, copy=False)
        if c in cats:
            arr = np.where(arr < 0, np.nan, arr)
        X[:, i] = arr
    return tx_ids, X, y


def feature_coverage_summary() -> dict[str, int]:
    return {"universal_v2": len(UNIVERSAL_FEATURES_V2)}
