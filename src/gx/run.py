"""Minimal deployment smoke; expanded by the framework PR."""

import argparse
import os
from pathlib import Path

import yaml

from gx.adapters.mlflow import MlflowTrackingStore
from gx.ports import TrackingStore


def smoke(config_path: Path, tracking: TrackingStore, run_id: str | None = None) -> str:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if config != {"module": "codegen", "name": "smoke", "kind": "smoke"}:
        raise ValueError("Only the deployment smoke configuration is supported")
    run = tracking.get(run_id) if run_id else tracking.create(config["module"], {})
    try:
        tracking.params(run.run_id, config)
        tracking.metrics(run.run_id, {"smoke_ok": 1.0})
    except BaseException:
        tracking.terminate(run.run_id, failed=True)
        raise
    tracking.terminate(run.run_id)
    return run.run_id


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--mlflow-run-id")
    args = parser.parse_args()
    tracking = MlflowTrackingStore(os.environ["MLFLOW_TRACKING_URI"])
    run_id = smoke(Path(args.config), tracking, args.mlflow_run_id)
    print(f"MLflow run_id={run_id}")


if __name__ == "__main__":
    main()
