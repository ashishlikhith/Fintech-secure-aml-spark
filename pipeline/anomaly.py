"""Unsupervised AML anomaly ensemble for unlabeled and sparse-entity datasets.

Drops zero/near-zero variance columns automatically (crucial for PaySim where sender
history collapses to zero) and blends:
  1. IsolationForest on signed-log scaled active features.
  2. Robust MAD/IQR high-tail anomaly score focused on amount, burst velocity,
     pass-through, and receiver fan-in outliers.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# Key directional AML risk dimensions where *high* values indicate unusual activity.
HIGH_RISK_OUTLIER_COLS = (
    "log_amt_usd",
    "sender_amt_ratio_mean",
    "sender_last_amt_ratio",
    "sender_tx_1h",
    "sender_vol_24h_usd",
    "sender_outflow_inflow_ratio_24h",
    "twohop_sender_fanin_prior",
    "twohop_sender_inflow_vol_24h",
    "recv_amt_ratio_mean",
    "recv_tx_1h",
    "recv_tx_24h",
    "recv_vol_24h_usd",
    "recv_near_thresh_24h",
    "recv_amt_share_24h",
)


def _signed_log(X: np.ndarray) -> np.ndarray:
    clean = np.nan_to_num(X.astype(np.float32, copy=False), nan=0.0, posinf=1e12, neginf=-1e12)
    return np.sign(clean) * np.log1p(np.abs(clean))


def _rank_pct(scores: np.ndarray) -> np.ndarray:
    """Fast tie-tolerant percentile rank in [0, 1] (higher = riskier)."""
    n = scores.size
    if n <= 1:
        return np.zeros(n, dtype=np.float32)
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(n, dtype=np.float32)
    ranks[order] = np.linspace(0.0, 1.0, n, dtype=np.float32)
    return ranks


def fit_score_unsupervised_ensemble(
    X: np.ndarray,
    feature_names: list[str],
    seed: int = 42,
    sample_size: int = 120_000,
    iso_weight: float = 0.85,
    min_non_mode_frac: float = 0.005,
    n_jobs: int = 4,
) -> dict[str, Any]:
    """Score transactions with 0 labels using active-column IsolationForest + robust tail z-score."""
    n = len(X)
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=min(sample_size, n), replace=False)

    # Drop dead / ultra-sparse columns (e.g. sender history on PaySim where 99.85% of senders are 1-tx).
    sample_raw = _signed_log(X[idx])
    stds = sample_raw.std(axis=0)
    meds = np.median(sample_raw, axis=0)
    non_mode_frac = np.mean(np.abs(sample_raw - meds) > 1e-6, axis=0)
    active_mask = (stds > 1e-4) & (non_mode_frac >= min_non_mode_frac)
    if not np.any(active_mask):
        active_mask = np.ones(X.shape[1], dtype=bool)
    active_cols = [f for f, keep in zip(feature_names, active_mask) if keep]

    sample_active = sample_raw[:, active_mask]
    scaler = StandardScaler().fit(sample_active)
    iso = IsolationForest(
        n_estimators=160,
        max_samples=512,
        n_jobs=n_jobs,
        random_state=seed,
    )
    iso.fit(np.clip(scaler.transform(sample_active), -10.0, 10.0))

    iso_scores = np.empty(n, dtype=np.float32)
    for s in range(0, n, 250_000):
        ch = _signed_log(X[s : s + 250_000])[:, active_mask]
        iso_scores[s : s + 250_000] = (-iso.score_samples(np.clip(scaler.transform(ch), -10.0, 10.0))).astype(np.float32)

    # Robust high-tail directional score using median + IQR (fallback to std when IQR=0).
    risk_idx = [i for i, f in enumerate(feature_names) if f in HIGH_RISK_OUTLIER_COLS and active_mask[i]]
    tail_scores = np.zeros(n, dtype=np.float32)
    if risk_idx:
        s_risk = _signed_log(X[idx][:, risk_idx])
        med = np.median(s_risk, axis=0)
        q25, q75 = np.percentile(s_risk, [25, 75], axis=0)
        scale = np.where((q75 - q25) > 1e-3, (q75 - q25) / 1.349, np.maximum(s_risk.std(axis=0), 1e-2))
        for s in range(0, n, 250_000):
            ch = _signed_log(X[s : s + 250_000][:, risk_idx])
            z_pos = np.clip((ch - med) / scale, 0.0, 8.0)
            # Combine mean high-tail shift and max extreme outlier so single-large transfers stand out too.
            tail_scores[s : s + 250_000] = (0.65 * z_pos.mean(axis=1) + 0.35 * z_pos.max(axis=1)).astype(np.float32)

    iso_rank = _rank_pct(iso_scores)
    tail_rank = _rank_pct(tail_scores)
    blend = (iso_weight * iso_rank + (1.0 - iso_weight) * tail_rank).astype(np.float32)
    return {
        "scores": blend,
        "iso_scores": iso_scores,
        "tail_scores": tail_scores,
        "active_features": active_cols,
        "dropped_constant_features": [f for f, keep in zip(feature_names, active_mask) if not keep],
        "risk_features_used": [feature_names[i] for i in risk_idx],
    }


def blend_rank_scores(
    supervised_scores: np.ndarray,
    anomaly_scores: np.ndarray,
    supervised_weight: float = 0.80,
) -> np.ndarray:
    """Rank-blend supervised transfer scores with unsupervised anomaly scores (scale-free)."""
    sup_r = _rank_pct(supervised_scores)
    ano_r = _rank_pct(anomaly_scores)
    return (supervised_weight * sup_r + (1.0 - supervised_weight) * ano_r).astype(np.float32)
