"""Minimal deployment smoke; expanded by the framework PR."""

import argparse
import os
from pathlib import Path

import mlflow
import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--mlflow-run-id")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if config != {"module": "codegen", "name": "smoke", "kind": "smoke"}:
        raise ValueError("Only the deployment smoke configuration is supported in v0")
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment(config["module"])
    with mlflow.start_run(run_id=args.mlflow_run_id) as run:
        mlflow.log_params(config)
        mlflow.log_metric("smoke_ok", 1.0)
        print(f"MLflow run_id={run.info.run_id}")


if __name__ == "__main__":
    main()
