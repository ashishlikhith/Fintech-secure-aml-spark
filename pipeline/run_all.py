"""Run the full native-Python AML pipeline end to end (ingest -> features -> train)."""

from __future__ import annotations

import argparse
from time import perf_counter

from pipeline.features import build_features
from pipeline.ingest import ingest_dataset
from pipeline.train import step_baselines, step_eval, step_lightgbm, step_xgboost


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force-ingest", action="store_true", help="Re-parse raw CSV even if cached parquet exists.")
    parser.add_argument("--skip-ingest", action="store_true")
    parser.add_argument("--skip-features", action="store_true")
    args = parser.parse_args()

    started = perf_counter()
    if not args.skip_ingest:
        ingest_dataset(force=args.force_ingest)
    if not args.skip_features:
        build_features()
    step_baselines()
    step_lightgbm()
    step_xgboost()
    step_eval()
    print(f"All stages completed in {perf_counter() - started:.2f}s.")


if __name__ == "__main__":
    main()
