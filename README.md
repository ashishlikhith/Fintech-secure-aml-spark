# Fintech Secure AML Analytics

End-to-end anti-money laundering (AML) detection and investigation pipeline built on the **full IBM AMLSim HI-Medium dataset** (**31,898,238** raw rows / **31,898,218** unique transactions, zero sampling) using **DuckDB + Parquet + XGBoost / LightGBM / scikit-learn + exact TreeSHAP**.

> **Scope note:** IBM AMLSim data is synthetic. Positive labels and model scores represent simulated laundering patterns, not real-world criminal evidence or a production banking system.
>
> The previous PySpark prototype (`HI-Small`, 500k sample, 3 features) is archived under the `spark-legacy` git tag.

## Architecture

```text
HI-Medium_Trans.csv (2.9 GB, 31.9M rows)
        │
        ▼  pipeline/ingest.py (DuckDB)
Deduplicate (20 dupes dropped) + validate + train-only FX table (15 currencies)
  ├── data/processed/transactions.parquet   (1.0 GB, integer-encoded, USD-normalized)
  ├── data/processed/accounts.parquet       (26 MB, 2,077,023 unique accounts)
  └── artifacts/metrics/{fx_rates,eda_overview}.json
        │
        ▼  pipeline/features.py (DuckDB SQL windows & ASOF joins)
42 strictly causal behavioral & graph-motif features (zero future leakage)
  └── data/processed/features.parquet       (1.6 GB, ZSTD compressed)
        │
        ▼  pipeline/train.py (5 models, dual chronological holdouts)
Train: Sep 1–11 (21.15M) | Val: Sep 12–13 (3.86M) | Test Normal: Sep 14–16 (6.88M) | Tail Stress: Sep 17–28 (6,987)
  ├── artifacts/models/       (2.7 MB: XGBoost, LightGBM, RF, SGD-LR, calibrators, schema)
  ├── artifacts/metrics/      (228 KB: summary, curves, slices, TreeSHAP global)
  ├── artifacts/alerts/       (2.3 MB: top 30,000 explained alerts with SHAP reason codes)
  └── data/aml.duckdb         (1.3 MB: persistent DuckDB views + precomputed summary tables)
```

## Key Dataset Findings (All 31.9M Rows)

- **Class imbalance:** 35,230 positives (**0.1104%**) across 2,077,023 accounts and 122,391 sender / 62,855 receiver banks.
- **Data quality:** 0 invalid timestamps, amounts, labels, or blank keys; 20 exact duplicates (0 laundering) removed.
- **Simulator tail shift:**
  - `Sep 1–16` (normal traffic): **31,891,251** rows, **31,346** positives (**0.0983%**).
  - `Sep 17–28` (tail): **6,987** rows, **4,084** positives (**58.45%**).
  - Evaluating on both holdouts keeps normal-traffic metrics honest.
- **Channel & currency structure:**
  - `ACH` carries **87.3%** of laundering (`30,746 / 35,230`, rate `0.7948%`). `Reinvestment` (`1.95M`) is 100% self-transfers (0 positives); `Wire` (`1.12M`) has 0 positives.
  - All 485,137 cross-currency rows have 0 positives. Fixed FX rates recovered strictly from train (`ts < 2022-09-12`) normalize all 15 currencies to USD before structuring features (`$1k–$50k USD` holds **84.1%** of positives).
  - Cross-bank transfers represent **99.0%** of positives (`0.1199%` vs. `0.0122%` same-bank).

## Benchmark Results (Unseen Chronological Holdouts)

All models trained on **100% of `Sep 1–11` (`21,149,134` rows)** with unweighted, naturally calibrated objectives; thresholds selected strictly on `Sep 12–13` validation F1; evaluated untouched on **`Sep 14–16` (`6,883,233` normal rows, `6,932` positives, `0.1007%` prevalence)** and **`Sep 17–28` (`6,987` tail rows, `58.45%` prevalence)**.

| Model | Normal PR-AUC | Lift vs. Prev | ROC-AUC | F1 | Precision | Recall | P@1000 | Brier (cal) | Tail PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rule_ach_cross_bank` | 0.0067 | 6.6× | 0.8682 | 0.0152 | 0.0077 | 0.8412 | 0.0060 | 0.00100 | 0.9019 |
| `lightgbm_rf` (100 trees) | 0.1534 | 152.3× | 0.9136 | 0.3141 | 0.2059 | 0.6620 | 0.1230 | 0.00087 | 0.8785 |
| `logistic_regression` (SGD) | 0.4641 | 460.8× | 0.9639 | 0.4844 | 0.5307 | 0.4455 | 0.9670 | 0.00070 | 0.9513 |
| `lightgbm_gbdt` (218 iters) | 0.5937 | 589.6× | 0.9806 | 0.6313 | 0.8028 | 0.5202 | 0.9660 | 0.00053 | 0.9839 |
| **`xgboost_gbdt` v1 (42f)** | **0.6322** | **627.7×** | **0.9888** | **0.6475** | **0.8557** | **0.5208** | **1.0000** | **0.00051** | **0.9871** |
| **`hi_full_v2` (53f)** | **0.6354** | **630.9×** | **0.9888** | **0.6528** | **0.8581** | **0.5268** | **0.9980** | — | **0.9870** |

- **Top TreeSHAP drivers (`xgboost_gbdt`):** payment format (`ACH`), new sender→receiver pair (`pair_prior_tx` / `pair_secs_prev_tx`), sender 1h/24h velocity, `$9k–$10k` structuring count (24h), sender fan-out & historical mean, reciprocal reverse transfers (`B→A`), payment format switching, log USD amount, and receiver fan-in.
- **Known gap surfaced by slice analysis:** At the single global threshold, recall is strong on `ACH` (`61.3%` v1 / `62.0%` v2) and regular accounts (`60.6%` v1 / `61.3%` v2), while non-ACH channels (`hi_non_ach_v2` ranks at `ROC=0.945`, `PR=0.0043`, kept as a separate optional lane) and bank `070` hub accounts (`>=1k prior tx`, `hi_hub_v2` `ROC=0.511`, `1.0×` lift — hard data ceiling without KYC context) remain muted at global cutoffs.

## v2 Cross-Dataset Stress Tests (6 Datasets, `55.2M` Rows)

Cross-dataset benchmarks exposed format overfitting, threshold miscalibration under shift, simulator-inverted graph signals (making naive pooling drop `HI-Medium` `0.571 → 0.070`), sparse one-time senders (`PaySim`), and bipartite `customer→merchant` graphs (`BankSim`, `Sparkov`). v2 adds 11 strictly causal universal features (rolling 24h inflow/outflow pass-through, 2-hop fan-in, burst ratios, receiver smurfing), a de-shortcutted 40-feature invariant model (`universal_hi_invariant`), an active-feature unsupervised anomaly ensemble, and a label-free 4-way router (`unseen_fmt`, `single_tx_sender_pct`, `sender_recv_overlap_pct`, `PSI`, tail-drop detector) with rank-budget alerting.

| Dataset (Match vs `HI-Medium`) | Rows | Auto-Picked Route (0 Labels) | v1 Baseline | v2 (No Target Labels) | In-Domain (Labeled) |
|---|---:|---|---:|---:|---:|
| `HI-Medium` (`100%`) | `31,898,218` | `full_hi_with_specialists` → `hi_full_v2` | `PR=0.6322`, `F1=0.6475` | **`PR=0.6354`**, **`F1=0.6528`** | `0.6354` |
| `SAML-D` (`~65%`) | `9,504,852` | `universal_invariant_transfer` → `universal_hi_invariant` | `42f`: `PR=0.0465` (`P@1000=0.102`) | **`PR=0.3680`** (`316.4×`, `P@100=1.000`, `P@1000=0.607`) | `0.9995` (`F1=0.994`) |
| `PaySim` (`~40%`) | `6,362,620` | `sparse_anomaly_fallback` → `unsupervised_ensemble` | `42f`: `ROC=0.2897` | **`PR=0.0089`**, **`ROC=0.7671`** (drops 28 dead cols) | `0.3899` (`F1=0.430`) |
| `BankSim` (`45.5%`) | `594,643` | `bipartite_or_high_drift_anomaly` → `unsupervised_ensemble` | — | **`PR=0.5578`** (`51.6×`, **`ROC=0.9896`**, `P@100=0.920`) | `0.9512` (`F1=0.875`) |
| `Sparkov` (`45.5%`) | `1,852,394` | `bipartite_or_high_drift_anomaly` → `unsupervised_ensemble` | — | **`PR=0.0858`** (`22.2×`, **`ROC=0.8726`**, `P@1000=0.253`) | `0.9485` (`F1=0.897`) |
| `FinFraud 5M` (`54.5%`) | `5,000,000` | `bipartite_or_high_drift_anomaly` → `unsupervised_ensemble` | — | `PR=0.0357` (`0.99×`, `ROC=0.4955`, flagged `PSI=5.65`) | `0.0376` (`ROC=0.517`, noisy labels) |

## Setup & Commands

```bash
# Install dependencies (Python 3.12+)
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt

# Place HI-Medium_Trans.csv at data/HI-Medium_Trans.csv, then run v1:
.venv/bin/python -m pipeline.ingest
.venv/bin/python -m pipeline.features
.venv/bin/python -m pipeline.train --step baselines
.venv/bin/python -m pipeline.train --step lightgbm
.venv/bin/python -m pipeline.train --step xgboost
.venv/bin/python -m pipeline.train --step eval

# Run v2 extra features, drift stats, training, and cross-dataset evaluation:
.venv/bin/python -m pipeline.features_v2 --dataset hi_medium
.venv/bin/python -m pipeline.train_v2 --step stats
.venv/bin/python -m pipeline.train_v2 --step primary
.venv/bin/python -m pipeline.train_v2 --step specialists
.venv/bin/python -m pipeline.train_v2 --step universal
.venv/bin/python -m pipeline.train_v2 --step invariant
.venv/bin/python -m pipeline.train_v2 --step eval

# Score any new CSV using a JSON column map:
.venv/bin/python -m pipeline.score_external --name my_dataset --csv path/to/file.csv --map-json map.json

# Run unit tests (strict future-leakage causality, router, anomaly, rank budget):
.venv/bin/python -m pytest -v tests/test_pipeline.py
```

## Project Layout

- `pipeline/config.py` — paths, chronological splits, DuckDB limits, v1 (42f) / v2 (53f) / universal (47f) / invariant (40f) schemas, human-readable labels.
- `pipeline/ingest.py` — CSV header/duplicate-`Account` validation, dedup, train-only FX table, Parquet & EDA exporter.
- `pipeline/features.py` — staged DuckDB SQL window & `ASOF JOIN` causal behavioral/graph features (v1).
- `pipeline/features_v2.py` — companion 11 strictly causal universal features (rolling 24h inflow/outflow, 2-hop fan-in, burst ratios, receiver smurfing).
- `pipeline/train.py` — resumable v1 per-model training, isotonic calibration, dual-holdout metrics, slices, TreeSHAP, alert export, `data/aml.duckdb`.
- `pipeline/train_v2.py` — resumable v2 training for `hi_full_v2`, non-`ACH`/Hub specialists, `universal_hi_v2`, `universal_hi_invariant`, and v1-vs-v2 evaluation.
- `pipeline/adapter.py` — canonical schema adapters for `SAML-D` and `PaySim` (dropping leaky columns).
- `pipeline/anomaly.py` — active-feature `IsolationForest` + robust high-tail z-score unsupervised ensemble (separate anomaly lane).
- `pipeline/router.py` — unsupervised readiness checker, PSI drift detector, tail-collapse detector, deterministic model router, rank-budget alerter.
- `pipeline/cross_dataset_eval.py` — resumable cross-dataset experiments (zero-shot, unsupervised, universal, in-domain, naive multi-dataset pooling).
- `pipeline/score_external.py` — generic CSV adapter, router, rank-budget scorer, and optional labeled evaluator for new datasets.
- `pipeline/run_all.py` — end-to-end v1 CLI runner.
- `tests/test_pipeline.py` — `pytest` suite (5 tests covering dedup, FX, v1 & v2 strict causality, 2-hop motifs, router, anomaly dead-column filtering, and tie-safe rank budgets).
