"""Only this module imports the MLflow SDK."""

from typing import Any

from mlflow import MlflowClient

from gx.ports import Metrics, RunRecord


class MlflowTrackingStore:
    def __init__(self, uri: str, client: Any = None) -> None:
        self.client = client if client is not None else MlflowClient(tracking_uri=uri)

    def _record(self, run: Any) -> RunRecord:
        return RunRecord(
            str(run.info.run_id),
            str(run.info.experiment_id),
            str(run.info.status),
            dict(run.data.params),
            dict(run.data.metrics),
            dict(run.data.tags),
        )

    def create(self, module: str, tags: dict[str, str]) -> RunRecord:
        experiment = self.client.get_experiment_by_name(module)
        experiment_id = (
            str(experiment.experiment_id)
            if experiment
            else str(self.client.create_experiment(module))
        )
        return self._record(self.client.create_run(experiment_id, tags=tags))

    def get(self, run_id: str) -> RunRecord:
        return self._record(self.client.get_run(run_id))

    def terminate(self, run_id: str, failed: bool = False) -> None:
        self.client.set_terminated(run_id, status="FAILED" if failed else "FINISHED")

    def params(self, run_id: str, values: dict[str, str]) -> None:
        for key, value in values.items():
            self.client.log_param(run_id, key, value)

    def metrics(self, run_id: str, values: Metrics) -> None:
        for key, value in values.items():
            self.client.log_metric(run_id, key, value)
