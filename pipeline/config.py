"""Shared paths, split boundaries, DuckDB settings, and feature schema."""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
ALERTS_DIR = ARTIFACTS_DIR / "alerts"

RAW_CSV_PATH = DATA_DIR / "HI-Medium_Trans.csv"
RAW_PARQUET_PATH = PROCESSED_DIR / "transactions_raw.parquet"
CLEAN_PARQUET_PATH = PROCESSED_DIR / "transactions.parquet"
ACCOUNTS_PARQUET_PATH = PROCESSED_DIR / "accounts.parquet"
FEATURES_PARQUET_PATH = PROCESSED_DIR / "features.parquet"
DUCKDB_PATH = DATA_DIR / "aml.duckdb"

FX_RATES_JSON = METRICS_DIR / "fx_rates.json"
EDA_OVERVIEW_JSON = METRICS_DIR / "eda_overview.json"
EVAL_SUMMARY_JSON = METRICS_DIR / "summary.json"
CURVES_JSON = METRICS_DIR / "curves.json"
SLICES_JSON = METRICS_DIR / "slices.json"
SHAP_GLOBAL_JSON = METRICS_DIR / "shap_global.json"
FEATURE_SCHEMA_JSON = MODELS_DIR / "feature_schema.json"
TEST_ALERTS_PARQUET = ALERTS_DIR / "test_alerts.parquet"

# Chronological day-aligned splits for HI-Medium (2022-09-01 through 2022-09-28).
# Days Sep 17-28 are the IBM AMLSim end-of-simulation tail (very low volume, ~55.6% laundering).
VAL_START = "2022-09-12 00:00:00"
TEST_NORMAL_START = "2022-09-14 00:00:00"
TEST_TAIL_START = "2022-09-17 00:00:00"

DUCKDB_MEMORY_LIMIT = "10GB"
DUCKDB_THREADS = 4
DUCKDB_TEMP_DIR = "/tmp/duckdb_aml_spill"

# Deterministic categorical mappings (sorted alphabetically).
# Stored as integer IDs; any unseen category at scoring time maps to -1.
PAYMENT_FORMATS = [
    "ACH",
    "Bitcoin",
    "Cash",
    "Cheque",
    "Credit Card",
    "Reinvestment",
    "Wire",
]

CURRENCIES = [
    "Australian Dollar",
    "Bitcoin",
    "Brazil Real",
    "Canadian Dollar",
    "Euro",
    "Mexican Peso",
    "Ruble",
    "Rupee",
    "Saudi Riyal",
    "Shekel",
    "Swiss Franc",
    "UK Pound",
    "US Dollar",
    "Yen",
    "Yuan",
]

# Strictly causal features (no IDs, no raw timestamps, no target-derived encodings).
NUMERIC_FEATURES = [
    "amt_usd",
    "log_amt_usd",
    "is_cross_currency",
    "is_cross_bank",
    "is_self_transfer",
    "is_near_threshold_usd",
    "is_structuring_band_usd",
    "is_round_amount_usd",
    "hour_sin",
    "hour_cos",
    "is_weekend",
    # Sender causal behavioral history
    "sender_prior_tx",
    "sender_prior_mean_usd",
    "sender_amt_ratio_mean",
    "sender_secs_prev_tx",
    "sender_tx_1h",
    "sender_tx_24h",
    "sender_vol_24h_usd",
    "sender_near_thresh_24h",
    "sender_unique_recvs_prior",
    "sender_prev_same_amt",
    "sender_fmt_switch",
    # Receiver causal behavioral history
    "recv_prior_tx",
    "recv_prior_mean_usd",
    "recv_amt_ratio_mean",
    "recv_secs_prev_tx",
    "recv_tx_1h",
    "recv_tx_24h",
    "recv_vol_24h_usd",
    "recv_unique_senders_prior",
    # Pair & graph / laundering-motif causal features
    "pair_prior_tx",
    "pair_secs_prev_tx",
    "is_reciprocal_prior",
    "reciprocal_secs_ago",
    "sender_secs_last_inflow",
    "sender_last_inflow_usd",
    "sender_passthrough_ratio",
    "sender_inflow_minus_outflow_prior_usd",
    "recv_secs_last_outflow",
]

CATEGORICAL_FEATURES = [
    "pay_fmt_id",
    "pay_curr_id",
    "recv_curr_id",
]

MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# Human-readable labels used by SHAP reason codes and the web UI.
FEATURE_LABELS = {
    "pay_fmt_id": "Payment format",
    "pay_curr_id": "Payment currency",
    "recv_curr_id": "Receiving currency",
    "amt_usd": "Amount (USD)",
    "log_amt_usd": "Log amount (USD)",
    "is_cross_currency": "Cross-currency transfer",
    "is_cross_bank": "Cross-bank transfer",
    "is_self_transfer": "Self-transfer (same account)",
    "is_near_threshold_usd": "Near $10k USD ($9k–$10k)",
    "is_structuring_band_usd": "Mid-band amount ($1k–$50k USD)",
    "is_round_amount_usd": "Round USD amount",
    "hour_sin": "Time of day (sin)",
    "hour_cos": "Time of day (cos)",
    "is_weekend": "Weekend transfer",
    "sender_prior_tx": "Sender prior tx count",
    "sender_prior_mean_usd": "Sender historical avg (USD)",
    "sender_amt_ratio_mean": "Amount vs sender avg ratio",
    "sender_secs_prev_tx": "Seconds since sender's last tx",
    "sender_tx_1h": "Sender tx count (past 1h)",
    "sender_tx_24h": "Sender tx count (past 24h)",
    "sender_vol_24h_usd": "Sender volume past 24h (USD)",
    "sender_near_thresh_24h": "Sender $9k–$10k tx (past 24h)",
    "sender_unique_recvs_prior": "Sender unique receivers (prior)",
    "sender_prev_same_amt": "Same amount as sender's prev tx",
    "sender_fmt_switch": "Payment format changed vs prev tx",
    "recv_prior_tx": "Receiver prior tx count",
    "recv_prior_mean_usd": "Receiver historical avg (USD)",
    "recv_amt_ratio_mean": "Amount vs receiver avg ratio",
    "recv_secs_prev_tx": "Seconds since receiver's last tx",
    "recv_tx_1h": "Receiver tx count (past 1h)",
    "recv_tx_24h": "Receiver tx count (past 24h)",
    "recv_vol_24h_usd": "Receiver volume past 24h (USD)",
    "recv_unique_senders_prior": "Receiver unique senders (prior)",
    "pair_prior_tx": "Prior tx on same sender→receiver pair",
    "pair_secs_prev_tx": "Seconds since same pair's last tx",
    "is_reciprocal_prior": "Prior reverse transfer (B→A)",
    "reciprocal_secs_ago": "Seconds since reverse transfer",
    "sender_secs_last_inflow": "Pass-through gap (last inflow→outflow)",
    "sender_last_inflow_usd": "Sender's last inflow (USD)",
    "sender_passthrough_ratio": "Outflow / last inflow ratio",
    "sender_inflow_minus_outflow_prior_usd": "Sender net prior balance flow (USD)",
    "recv_secs_last_outflow": "Seconds since receiver sent funds",
}


# Strictly causal v2 universal features (computed purely from ts, sender, receiver, amt_usd).
# Adds rolling 24h inflow/outflow pass-through, exact causal 2-hop fan-in, scale-invariant
# burst ratios, and receiver-side smurfing features to close blind spots on non-ACH, hubs,
# PaySim (one-time senders), and layered typologies.
EXTRA_UNIVERSAL_FEATURES = [
    "sender_inflow_count_prior",
    "sender_inflow_24h_usd",
    "sender_outflow_inflow_ratio_24h",
    "twohop_sender_fanin_prior",
    "twohop_sender_inflow_vol_24h",
    "sender_burst_1h_to_24h",
    "sender_last_amt_ratio",
    "recv_burst_1h_to_24h",
    "recv_near_thresh_24h",
    "recv_unique_senders_ratio",
    "recv_amt_share_24h",
]

SCHEMA_DEPENDENT_FEATURES = [
    "pay_fmt_id",
    "pay_curr_id",
    "recv_curr_id",
    "is_cross_currency",
    "is_cross_bank",
    "sender_fmt_switch",
]

# Features empirically observed to invert risk sign across simulators (e.g. HI-Medium vs SAML-D)
# or tie tightly to simulator-specific account density/cadence. Used for de-shortcut ablation.
SIMULATOR_SENSITIVE_FEATURES = [
    "is_reciprocal_prior",
    "reciprocal_secs_ago",
    "sender_prior_tx",
    "recv_unique_senders_prior",
    "pair_prior_tx",
    "sender_tx_24h",
    "sender_near_thresh_24h",
]

MODEL_FEATURES_V2 = MODEL_FEATURES + EXTRA_UNIVERSAL_FEATURES
UNIVERSAL_FEATURES_V2 = [f for f in MODEL_FEATURES_V2 if f not in SCHEMA_DEPENDENT_FEATURES]
INVARIANT_FEATURES_V2 = [f for f in UNIVERSAL_FEATURES_V2 if f not in SIMULATOR_SENSITIVE_FEATURES]

EXTRA_FEATURES_PARQUET_PATH = PROCESSED_DIR / "extra_features.parquet"
V2_ARTIFACTS_DIR = ARTIFACTS_DIR / "v2"
V2_MODELS_DIR = V2_ARTIFACTS_DIR / "models"
V2_METRICS_DIR = V2_ARTIFACTS_DIR / "metrics"
V2_REPORT_JSON = V2_METRICS_DIR / "v2_comparison_report.json"
MODEL_REGISTRY_JSON = V2_MODELS_DIR / "registry.json"
HI_TRAIN_STATS_JSON = V2_MODELS_DIR / "hi_train_stats.json"

FEATURE_LABELS.update(
    {
        "sender_inflow_count_prior": "Sender prior inflow count",
        "sender_inflow_24h_usd": "Sender inflow past 24h (USD)",
        "sender_outflow_inflow_ratio_24h": "Sender 24h outflow / inflow ratio",
        "twohop_sender_fanin_prior": "2-hop fan-in (unique upstream senders)",
        "twohop_sender_inflow_vol_24h": "2-hop upstream 24h inflow volume (USD)",
        "sender_burst_1h_to_24h": "Sender velocity burst (1h / 24h share)",
        "sender_last_amt_ratio": "Amount vs sender's previous tx ratio",
        "recv_burst_1h_to_24h": "Receiver velocity burst (1h / 24h share)",
        "recv_near_thresh_24h": "Receiver $9k–$10k inflows (past 24h)",
        "recv_unique_senders_ratio": "Receiver fan-in uniqueness ratio",
        "recv_amt_share_24h": "Amount share of receiver's 24h volume",
    }
)


def ensure_dirs() -> None:
    """Create all output directories if they do not exist."""
    for path in (
        PROCESSED_DIR,
        ARTIFACTS_DIR,
        MODELS_DIR,
        METRICS_DIR,
        ALERTS_DIR,
        V2_ARTIFACTS_DIR,
        V2_MODELS_DIR,
        V2_METRICS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
    Path(DUCKDB_TEMP_DIR).mkdir(parents=True, exist_ok=True)
