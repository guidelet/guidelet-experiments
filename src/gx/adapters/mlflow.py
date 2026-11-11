"""Only this module imports the MLflow SDK."""

import json
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Protocol

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from gx.ports import Json, MetadataUnavailable, Metrics, RunRecord


class MlflowExperimentLike(Protocol):
    @property
    def experiment_id(self) -> str: ...


class MlflowRunInfoLike(Protocol):
    @property
    def run_id(self) -> str: ...
    @property
    def experiment_id(self) -> str: ...
    @property
    def status(self) -> str: ...


class MlflowRunDataLike(Protocol):
    @property
    def params(self) -> Mapping[str, str]: ...
    @property
    def metrics(self) -> Mapping[str, float]: ...
    @property
    def tags(self) -> Mapping[str, str]: ...


class MlflowRunLike(Protocol):
    @property
    def info(self) -> MlflowRunInfoLike: ...
    @property
    def data(self) -> MlflowRunDataLike: ...


class MlflowRunPageLike(Protocol):
    @property
    def token(self) -> str | None: ...
    def __iter__(self) -> Iterator[MlflowRunLike]: ...


class MlflowClientLike(Protocol):
    """Only the MlflowClient methods this adapter calls. SDK return objects stay opaque."""

    def get_experiment_by_name(self, name: str, /) -> MlflowExperimentLike | None: ...
    def create_experiment(self, name: str, /) -> str: ...
    def create_run(self, experiment_id: str, /, *, tags: dict[str, str]) -> MlflowRunLike: ...
    def get_run(self, run_id: str, /) -> MlflowRunLike: ...
    def set_terminated(self, run_id: str, /, *, status: str) -> object: ...
    def log_param(self, run_id: str, key: str, value: str, /) -> object: ...
    def log_metric(self, run_id: str, key: str, value: float, /) -> object: ...
    def set_tag(self, run_id: str, key: str, value: str, /) -> object: ...
    def log_artifact(self, run_id: str, local_path: str, /) -> object: ...
    def search_experiments(self) -> Iterable[MlflowExperimentLike]: ...
    def search_runs(
        self, experiment_ids: list[str], /, *, max_results: int, page_token: str | None
    ) -> MlflowRunPageLike: ...
    def download_artifacts(self, run_id: str, path: str, /) -> str: ...


class MlflowTrackingStore:
    def __init__(self, uri: str, client: MlflowClientLike | None = None) -> None:
        self.client: MlflowClientLike = (
            client if client is not None else MlflowClient(tracking_uri=uri)
        )

    def _record(self, run: MlflowRunLike) -> RunRecord:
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
        return self._record(self.client.create_run(experiment_id, tags={"module": module, **tags}))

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

    def tag(self, run_id: str, key: str, value: str) -> None:
        self.client.set_tag(run_id, key, value)

    def artifact(self, run_id: str, path: Path) -> None:
        self.client.log_artifact(run_id, str(path))

    def list_runs(self) -> list[RunRecord]:
        ids = [str(e.experiment_id) for e in self.client.search_experiments()]
        records: list[RunRecord] = []
        token: str | None = None
        if not ids:
            return records
        while True:
            page = self.client.search_runs(ids, max_results=1000, page_token=token)
            records.extend(self._record(run) for run in page)
            token = page.token
            if not token:
                return records

    def metadata(self, run_id: str) -> Json:
        try:
            path = Path(self.client.download_artifacts(run_id, "run_meta.json"))
        except FileNotFoundError as error:
            raise MetadataUnavailable(run_id) from error
        except MlflowException as error:
            if error.error_code == "RESOURCE_DOES_NOT_EXIST":
                raise MetadataUnavailable(run_id) from error
            raise
        value: Json = json.loads(path.read_text(encoding="utf-8"))
        return value
