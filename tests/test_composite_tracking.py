import json
import logging
from pathlib import Path
from typing import Literal

import pytest
import yaml

from gx.adapters.hf_tracking import HF_SYNC_COMMIT_TAG, HuggingFaceTrackingSink
from gx.adapters.tensorboard import TensorBoardSink, read_scalars
from gx.composition import build_composite_store, tracking_config_from_env
from gx.ports import Json, Metrics, Publication, RunRecord, TrackingStore
from gx.tracking_composite import CompositeTrackingStore
from tests.fakes import FakeHub, FakeStore


class FlakySink:
    def __init__(self, fail_times: int = 1) -> None:
        self.fail_times = fail_times
        self.events: list[tuple[str, str]] = []

    def _step(self, op: str, run_id: str) -> None:
        if self.fail_times > 0:
            self.fail_times -= 1
            raise RuntimeError(f"sink offline on {op}")
        self.events.append((op, run_id))

    def params(self, run_id: str, values: dict[str, str]) -> None:
        self._step("params", run_id)

    def metrics(self, run_id: str, values: Metrics) -> None:
        self._step("metrics", run_id)

    def tag(self, run_id: str, key: str, value: str) -> None:
        self._step("tag", run_id)

    def artifact(self, run_id: str, path: Path) -> None:
        self._step("artifact", run_id)

    def terminate(self, run_id: str, failed: bool = False) -> None:
        self._step("terminate", run_id)


class FailingPrimary(FakeStore):
    def create(self, module: str, tags: dict[str, str]) -> RunRecord:
        raise RuntimeError("MLflow primary unavailable")


class FlakyHub(FakeHub):
    def __init__(self, fail_times: int, secret_in_error: str = "") -> None:
        super().__init__()
        self.fail_times, self.secret_in_error, self.attempts = fail_times, secret_in_error, 0

    def publish(
        self, folder: Path, repo: str, repo_type: Literal["model", "dataset"], branch: str
    ) -> Publication:
        self.attempts += 1
        if self.attempts <= self.fail_times:
            raise ConnectionError(f"network down {self.secret_in_error}")
        return super().publish(folder, repo, repo_type, branch)


def test_tracking_store_contract_shared_between_fake_and_composite(tmp_path: Path) -> None:
    meta_file = tmp_path / "run_meta.json"
    meta_file.write_text(json.dumps({"config": {"module": "codegen", "name": "smoke"}}))
    stores: list[TrackingStore] = [FakeStore(), CompositeTrackingStore(FakeStore())]
    for store in stores:
        run = store.create("codegen", {"env": "test"})
        store.params(run.run_id, {"lr": "0.01"})
        store.metrics(run.run_id, {"acc": 0.9})
        store.tag(run.run_id, "stage", "eval")
        store.artifact(run.run_id, meta_file)
        store.terminate(run.run_id, failed=False)
        loaded = store.get(run.run_id)
        assert loaded.status == "FINISHED" and loaded.params == {"lr": "0.01"}
        assert loaded.metrics == {"acc": 0.9} and loaded.tags["stage"] == "eval"
        assert len(store.list_runs()) == 1
        assert store.metadata(run.run_id)["config"]["name"] == "smoke"


def test_secondary_sink_failure_warns_and_queues_then_replays(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    primary = FakeStore()
    flaky = FlakySink(fail_times=1)
    composite = CompositeTrackingStore(
        primary, sinks=[("flaky", flaky)], pending_path=tmp_path / "tracking_pending.json"
    )
    run = composite.create("codegen", {})
    with caplog.at_level(logging.WARNING):
        composite.metrics(run.run_id, {"loss": 1.5})
    assert primary.get(run.run_id).metrics == {"loss": 1.5}
    assert any("flaky" in rec.message for rec in caplog.records)
    pending = composite.read_pending()
    assert len(pending) == 1 and pending[0]["op"] == "metrics"

    composite.terminate(run.run_id, failed=False)
    assert composite.read_pending() == []
    assert flaky.events == [("metrics", run.run_id), ("terminate", run.run_id)]


def test_primary_mlflow_failure_propagates_immediately() -> None:
    composite = CompositeTrackingStore(FailingPrimary(), sinks=[("flaky", FlakySink(0))])
    with pytest.raises(RuntimeError, match="MLflow primary unavailable"):
        composite.create("codegen", {})


def test_tensorboard_sink_writes_monotonic_scalars_per_key(tmp_path: Path) -> None:
    sink = TensorBoardSink(tmp_path)
    run_id = "a" * 32
    sink.metrics(run_id, {"loss": 1.0, "acc": 0.25})
    sink.metrics(run_id, {"loss": 0.5, "acc": 0.75})
    sink.metrics(run_id, {"loss": 0.125})
    sink.terminate(run_id, failed=False)
    log_dir = tmp_path / run_id / "runs"
    scalars = read_scalars(log_dir)
    assert scalars["loss"] == [(0, 1.0), (1, 0.5), (2, 0.125)]
    assert scalars["acc"] == [(0, 0.25), (1, 0.75)]


def test_hf_tracking_sink_retries_tags_commit_and_never_logs_token(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    secret_token = "hf_SUPER_SECRET_TOKEN_VALUE_999"
    primary = FakeStore()
    hub = FlakyHub(fail_times=2)
    tb = TensorBoardSink(tmp_path)
    hf_sink = HuggingFaceTrackingSink(hub, primary, tmp_path, sync_every=2, max_retries=3)
    composite = CompositeTrackingStore(
        primary, sinks=[("tensorboard", tb), ("hf", hf_sink)], pending_path=tmp_path / "tracking_pending.json"
    )
    run = composite.create("codegen", {})
    meta_path = tmp_path / "run_meta.json"
    meta: Json = {"config": {"module": "codegen", "name": "smoke", "seed": 42}}
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    composite.artifact(run.run_id, meta_path)

    with caplog.at_level(logging.WARNING):
        composite.metrics(run.run_id, {"pass_at_1": 0.5, "mean_seconds": 1.2})
        assert hub.attempts == 0
        composite.metrics(run.run_id, {"pass_at_1": 0.75, "peak_vram_mib": 4096.0})

    assert hub.attempts == 3
    assert primary.get(run.run_id).tags[HF_SYNC_COMMIT_TAG] == "b" * 40
    assert hub.publications[0][0] == "guidelet/codegen-smoke"
    assert any(k.startswith("runs/events.out.tfevents.") for k in hub.files)
    assert json.loads(hub.files["metrics/quality.json"]) == {"pass_at_1": 0.75}
    assert json.loads(hub.files["metrics/performance.json"]) == {"mean_seconds": 1.2, "peak_vram_mib": 4096.0}
    assert yaml.safe_load(hub.files["config.yaml"])["name"] == "smoke"

    exhausted_hub = FlakyHub(fail_times=5, secret_in_error=secret_token)
    failing_hf = HuggingFaceTrackingSink(exhausted_hub, primary, tmp_path, sync_every=0, max_retries=2)
    comp2 = CompositeTrackingStore(primary, sinks=[("hf", failing_hf)], pending_path=tmp_path / "pending2.json")
    with caplog.at_level(logging.WARNING):
        comp2.terminate(run.run_id, failed=False)
    assert exhausted_hub.attempts == 2 and len(comp2.read_pending()) == 1
    assert secret_token not in caplog.text


def test_default_unconfigured_composite_has_only_mlflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GX_TRACKING_TENSORBOARD", raising=False)
    monkeypatch.delenv("GX_TRACKING_HF_SYNC", raising=False)
    cfg = tracking_config_from_env()
    assert cfg.tensorboard is False and cfg.hf_sync is False
    primary = FakeStore()
    hub = FakeHub()
    store = build_composite_store(primary, tmp_path, hub)
    assert store.sinks == ()
    run = store.create("codegen", {})
    store.metrics(run.run_id, {"ok": 1.0})
    assert primary.get(run.run_id).metrics == {"ok": 1.0} and not hub.publications
