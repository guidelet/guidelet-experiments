"""MLflow tracking is injected/mocked in network-free tests."""

import json
import os

import mlflow


def flatten(value, prefix=""):
    result = {}
    for key, item in value.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(item, dict):
            result.update(flatten(item, name))
        else:
            result[name] = json.dumps(item, sort_keys=True) if not isinstance(item, str) else item
    return result


class Tracker:
    def __init__(self, module, run_id=None):
        mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
        mlflow.set_experiment(module)
        self.run = mlflow.start_run(run_id=run_id)
        self.run_id = self.run.info.run_id

    def lineage(self, meta, directory):
        params = flatten(meta)
        mlflow.log_params({k: v[:5900] for k, v in params.items()})
        mlflow.set_tags({"dirty": str(meta["dirty"]).lower(), "gx_run_id": directory.name})
        mlflow.log_artifact(str(directory / "run_meta.json"))

    def metrics(self, values):
        mlflow.log_metrics(values)

    def artifact(self, path):
        mlflow.log_artifact(str(path))

    def hub_url(self, url):
        mlflow.set_tag("hf_url", url)

    def finish(self, failed=False):
        mlflow.end_run(status="FAILED" if failed else "FINISHED")
