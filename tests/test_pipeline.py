"""Tests for ingestion, deduplication, FX normalization, strict causality, and metrics."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pytest

from pipeline.features import build_features
from pipeline.ingest import ingest_dataset
from pipeline.train import _best_f1_threshold, _confusion_at, _precision_recall_at_k


def _write_synthetic_csv(path: Path, rows: list[list[object]]) -> None:
    header = [
        "Timestamp",
        "From Bank",
        "Account",
        "To Bank",
        "Account",
        "Amount Received",
        "Receiving Currency",
        "Amount Paid",
        "Payment Currency",
        "Payment Format",
        "Is Laundering",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def _sample_rows() -> list[list[object]]:
    base = datetime(2022, 9, 1, 10, 0)
    rows: list[list[object]] = [
        # Cross-currency FX anchor rows: 1 USD = 2 Euro in train window.
        [(base + timedelta(minutes=0)).strftime("%Y/%m/%d %H:%M"), "010", "A1", "020", "B1", 100.0, "US Dollar", 200.0, "Euro", "Wire", 0],
        [(base + timedelta(minutes=5)).strftime("%Y/%m/%d %H:%M"), "010", "A1", "020", "B1", 200.0, "Euro", 100.0, "US Dollar", "Wire", 0],
        # Same-minute / later behavioral & pass-through rows.
        [(base + timedelta(minutes=10)).strftime("%Y/%m/%d %H:%M"), "020", "B1", "030", "C1", 9500.0, "US Dollar", 9500.0, "US Dollar", "ACH", 1],
        [(base + timedelta(minutes=20)).strftime("%Y/%m/%d %H:%M"), "030", "C1", "010", "A1", 9400.0, "US Dollar", 9400.0, "US Dollar", "ACH", 1],
        # Reciprocal B1 -> A1 after A1 -> B1.
        [(base + timedelta(minutes=30)).strftime("%Y/%m/%d %H:%M"), "020", "B1", "010", "A1", 500.0, "US Dollar", 500.0, "US Dollar", "Cheque", 0],
        # Self-transfer.
        [(base + timedelta(minutes=40)).strftime("%Y/%m/%d %H:%M"), "010", "A1", "010", "A1", 250.0, "US Dollar", 250.0, "US Dollar", "Reinvestment", 0],
        # Exact duplicate of the first row (should be removed).
        [(base + timedelta(minutes=0)).strftime("%Y/%m/%d %H:%M"), "010", "A1", "020", "B1", 100.0, "US Dollar", 200.0, "Euro", "Wire", 0],
        # Invalid rows that must be rejected (blank bank, negative amount, bad label).
        [(base + timedelta(minutes=50)).strftime("%Y/%m/%d %H:%M"), "", "A1", "020", "B1", 10.0, "US Dollar", 10.0, "US Dollar", "ACH", 0],
        [(base + timedelta(minutes=51)).strftime("%Y/%m/%d %H:%M"), "010", "A1", "020", "B1", -5.0, "US Dollar", -5.0, "US Dollar", "ACH", 0],
        [(base + timedelta(minutes=52)).strftime("%Y/%m/%d %H:%M"), "010", "A1", "020", "B1", 10.0, "US Dollar", 10.0, "US Dollar", "ACH", 2],
    ]
    return rows


def test_ingest_handles_duplicate_headers_dedup_validation_and_fx(tmp_path: Path) -> None:
    csv_path = tmp_path / "raw.csv"
    _write_synthetic_csv(csv_path, _sample_rows())
    eda = ingest_dataset(
        csv_path=csv_path,
        raw_parquet=tmp_path / "raw.parquet",
        clean_parquet=tmp_path / "clean.parquet",
        accounts_parquet=tmp_path / "accounts.parquet",
        fx_json=tmp_path / "fx.json",
        eda_json=tmp_path / "eda.json",
        val_start="2022-09-02 00:00:00",
        test_normal_start="2022-09-03 00:00:00",
        test_tail_start="2022-09-04 00:00:00",
        force=True,
    )
    assert eda["audit"]["raw_rows"] == 10
    assert eda["audit"]["invalid_rows"] == 3
    assert eda["audit"]["exact_duplicates_removed"] == 1
    assert eda["audit"]["clean_unique_rows"] == 6

    fx = json.loads((tmp_path / "fx.json").read_text(encoding="utf-8"))
    assert fx["units_per_1_usd"]["Euro"] == pytest.approx(2.0)

    con = duckdb.connect()
    rows = con.execute(
        f"SELECT amt_usd, pay_fmt, label FROM '{tmp_path / 'clean.parquet'}' ORDER BY tx_id"
    ).fetchall()
    assert rows[0][0] == pytest.approx(100.0)  # 200 Euro converted at 2 Euro/USD -> $100 USD


def test_features_are_strictly_causal_and_capture_graph_motifs(tmp_path: Path) -> None:
    rows_a = _sample_rows()[:6]
    # Add a huge future burst on minute +180 in dataset B only.
    rows_b = list(rows_a) + [
        ["2022/09/01 13:00", "010", "A1", "020", "B1", 999999.0, "US Dollar", 999999.0, "US Dollar", "ACH", 1],
        ["2022/09/01 13:01", "020", "B1", "030", "C1", 888888.0, "US Dollar", 888888.0, "US Dollar", "ACH", 1],
    ]

    for tag, rows in (("a", rows_a), ("b", rows_b)):
        sub = tmp_path / tag
        sub.mkdir()
        _write_synthetic_csv(sub / "raw.csv", rows)
        ingest_dataset(
            csv_path=sub / "raw.csv",
            raw_parquet=sub / "raw.parquet",
            clean_parquet=sub / "clean.parquet",
            accounts_parquet=sub / "accounts.parquet",
            fx_json=sub / "fx.json",
            eda_json=sub / "eda.json",
            val_start="2022-09-02 00:00:00",
            test_normal_start="2022-09-03 00:00:00",
            test_tail_start="2022-09-04 00:00:00",
            force=True,
        )
        build_features(
            clean_parquet=sub / "clean.parquet",
            features_parquet=sub / "features.parquet",
            work_dir=sub / "work",
        )

    con = duckdb.connect()
    df_a = con.execute(f"SELECT * EXCLUDE (label) FROM '{tmp_path / 'a' / 'features.parquet'}' ORDER BY tx_id").df()
    df_b = con.execute(
        f"SELECT * EXCLUDE (label) FROM '{tmp_path / 'b' / 'features.parquet'}' WHERE ts < TIMESTAMP '2022-09-01 12:00:00' ORDER BY tx_id"
    ).df()
    assert df_a.equals(df_b), "Future transactions must never alter earlier feature values!"

    # Verify pass-through & reciprocity motifs on dataset A.
    # tx_id 2 is B1 -> C1 at +10m (after B1 received $100 from A1 at +5m -> gap = 300s).
    pass_row = df_a.iloc[2]
    assert pass_row["sender_secs_last_inflow"] == pytest.approx(300.0)
    assert pass_row["is_near_threshold_usd"] == 1
    assert pass_row["is_cross_bank"] == 1

    # tx_id 4 is B1 -> A1 at +30m (reciprocal to A1 -> B1 at 0m and +5m).
    recip_row = df_a.iloc[4]
    assert recip_row["is_reciprocal_prior"] == 1
    assert recip_row["reciprocal_secs_ago"] == pytest.approx(1500.0)

    # tx_id 5 is A1 -> A1 self-transfer.
    assert df_a.iloc[5]["is_self_transfer"] == 1


def test_threshold_confusion_and_precision_at_k() -> None:
    labels = np.array([1, 0, 1, 0, 0], dtype=np.int8)
    scores = np.array([0.9, 0.8, 0.8, 0.2, 0.1], dtype=np.float32)

    thr, f1 = _best_f1_threshold(labels, scores)
    assert thr == pytest.approx(0.8)
    assert f1 == pytest.approx(0.8)

    cm = _confusion_at(labels, scores, thr)
    assert (cm["tp"], cm["fp"], cm["fn"], cm["tn"]) == (2, 1, 0, 2)

    pak = _precision_recall_at_k(labels, scores, (1, 3))
    assert pak["1"]["precision"] == pytest.approx(1.0)
    assert pak["3"]["recall"] == pytest.approx(1.0)


def test_extra_features_v2_are_strictly_causal_and_compute_twohop(tmp_path: Path) -> None:
    from pipeline.features_v2 import build_extra_features

    base = datetime(2022, 9, 1, 10, 0)
    rows_a = [
        # Two distinct upstream senders (D1, E1) pay B1 near $10k before B1 sends to C1.
        [(base + timedelta(minutes=0)).strftime("%Y/%m/%d %H:%M"), "010", "D1", "020", "B1", 9500.0, "US Dollar", 9500.0, "US Dollar", "ACH", 1],
        [(base + timedelta(minutes=5)).strftime("%Y/%m/%d %H:%M"), "010", "E1", "020", "B1", 9600.0, "US Dollar", 9600.0, "US Dollar", "ACH", 1],
        [(base + timedelta(minutes=10)).strftime("%Y/%m/%d %H:%M"), "020", "B1", "030", "C1", 19000.0, "US Dollar", 19000.0, "US Dollar", "ACH", 1],
    ]
    rows_b = list(rows_a) + [
        [(base + timedelta(minutes=120)).strftime("%Y/%m/%d %H:%M"), "010", "F1", "020", "B1", 500000.0, "US Dollar", 500000.0, "US Dollar", "ACH", 1],
        [(base + timedelta(minutes=125)).strftime("%Y/%m/%d %H:%M"), "020", "B1", "030", "C1", 499000.0, "US Dollar", 499000.0, "US Dollar", "ACH", 1],
    ]
    for tag, rows in (("a", rows_a), ("b", rows_b)):
        sub = tmp_path / tag
        sub.mkdir()
        _write_synthetic_csv(sub / "raw.csv", rows)
        ingest_dataset(
            csv_path=sub / "raw.csv",
            raw_parquet=sub / "raw.parquet",
            clean_parquet=sub / "clean.parquet",
            accounts_parquet=sub / "accounts.parquet",
            fx_json=sub / "fx.json",
            eda_json=sub / "eda.json",
            val_start="2022-09-02 00:00:00",
            test_normal_start="2022-09-03 00:00:00",
            test_tail_start="2022-09-04 00:00:00",
            force=True,
        )
        build_features(sub / "clean.parquet", sub / "features.parquet", sub / "w1")
        build_extra_features(sub / "clean.parquet", sub / "features.parquet", sub / "extra.parquet", sub / "w2")

    con = duckdb.connect()
    df_a = con.execute(f"SELECT * FROM '{tmp_path / 'a' / 'extra.parquet'}' ORDER BY tx_id").df()
    df_b = con.execute(f"SELECT * FROM '{tmp_path / 'b' / 'extra.parquet'}' WHERE tx_id < 3 ORDER BY tx_id").df()
    assert df_a.equals(df_b), "Future transactions must never alter earlier v2 features!"
    # Second inflow to B1 saw 1 prior near-$10k inflow.
    assert df_a.iloc[1]["recv_near_thresh_24h"] == 1
    # B1 -> C1 at +10m saw 2 unique upstream senders and $19,100 inflow in past 24h.
    assert df_a.iloc[2]["twohop_sender_fanin_prior"] == 2
    assert df_a.iloc[2]["sender_inflow_count_prior"] == 2
    assert df_a.iloc[2]["sender_inflow_24h_usd"] == pytest.approx(19100.0)


def test_router_anomaly_and_rank_budget() -> None:
    from pipeline.anomaly import fit_score_unsupervised_ensemble
    from pipeline.router import rank_budget_alerts, select_strategy

    base = {
        "tail_volume_drop_flag": False,
        "tail_drop_start_date": None,
        "last_20pct_volume_vs_median": 1.0,
        "has_bank_ids": True,
        "has_currencies": True,
        "unseen_pay_fmt_pct": 0.0,
        "unseen_pay_curr_pct": 0.0,
        "unseen_recv_curr_pct": 0.0,
        "single_tx_sender_pct": 5.0,
        "sender_recv_overlap_pct": 45.0,
        "avg_tx_per_sender": 12.0,
        "mean_feature_psi": 0.1,
    }
    assert select_strategy(base)["route"] == "full_hi_with_specialists"
    assert select_strategy({**base, "unseen_pay_fmt_pct": 36.5, "mean_feature_psi": 0.9})["route"] == "universal_invariant_transfer"
    assert select_strategy({**base, "single_tx_sender_pct": 99.8})["route"] == "sparse_anomaly_fallback"
    assert select_strategy({**base, "sender_recv_overlap_pct": 0.0, "unseen_pay_fmt_pct": 100.0})["route"] == "bipartite_or_high_drift_anomaly"
    assert select_strategy({**base, "mean_feature_psi": 2.1, "unseen_pay_fmt_pct": 75.0})["route"] == "bipartite_or_high_drift_anomaly"

    # Unsupervised ensemble must drop zero-variance dead columns and keep scores in [0, 1].
    rng = np.random.default_rng(7)
    X = np.column_stack([np.zeros(200), rng.normal(0, 1, 200), rng.exponential(2.0, 200)]).astype(np.float32)
    out = fit_score_unsupervised_ensemble(X, ["dead_col", "log_amt_usd", "recv_tx_1h"], seed=7, sample_size=200, n_jobs=1)
    assert "dead_col" in out["dropped_constant_features"]
    assert float(out["scores"].min()) >= 0.0 and float(out["scores"].max()) <= 1.0

    # Rank budget must select exact k even when ties exist.
    tied = np.array([0.9, 0.8, 0.8, 0.8, 0.1], dtype=np.float32)
    mask = rank_budget_alerts(tied, top_k=2)
    assert int(mask.sum()) == 2
    assert bool(mask[0]) is True
