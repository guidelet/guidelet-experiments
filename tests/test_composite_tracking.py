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
from gx.tracking_composite import DEFAULT_SINKS_PENDING_FILE, CompositeTrackingStore
from tests.fakes import FakeClock, FakeHub, FakeStore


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

    def sync_branch(
        self, folder: Path, repo: str, repo_type: Literal["model", "dataset"], branch: str
    ) -> Publication:
        self.attempts += 1
        if self.attempts <= self.fail_times:
            raise ConnectionError(f"network down {self.secret_in_error}")
        return super().sync_branch(folder, repo, repo_type, branch)


def test_tracking_store_contract_shared_between_fake_and_composite(tmp_path: Path) -> None:
    meta_file = tmp_path / "run_meta.json"
    meta_file.write_text(json.dumps({"config": {"module": "codegen", "name": "smoke"}}))
    stores: list[TrackingStore] = [FakeStore(), CompositeTrackingStore(FakeStore(), FakeClock())]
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
        assert len(store.list_runs()) == 1 and store.metadata(run.run_id)["config"]["name"] == "smoke"


def test_secondary_sink_failure_warns_and_queues_then_replays(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    primary, flaky = FakeStore(), FlakySink(fail_times=1)
    composite = CompositeTrackingStore(
        primary,
        FakeClock(),
        sinks=[("flaky", flaky)],
        pending_path=tmp_path / DEFAULT_SINKS_PENDING_FILE,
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
    composite = CompositeTrackingStore(FailingPrimary(), FakeClock(), sinks=[("flaky", FlakySink(0))])
    with pytest.raises(RuntimeError, match="MLflow primary unavailable"):
        composite.create("codegen", {})


def test_tensorboard_sink_writes_monotonic_scalars_per_key(tmp_path: Path) -> None:
    sink, run_id = TensorBoardSink(tmp_path), "a" * 32
    sink.metrics(run_id, {"loss": 1.0, "acc": 0.25})
    sink.metrics(run_id, {"loss": 0.5, "acc": 0.75})
    sink.metrics(run_id, {"loss": 0.125})
    sink.terminate(run_id, failed=False)
    scalars = read_scalars(tmp_path / run_id / "runs")
    assert scalars["loss"] == [(0, 1.0), (1, 0.5), (2, 0.125)]
    assert scalars["acc"] == [(0, 0.25), (1, 0.75)]


def test_hf_tracking_sink_retries_tags_commit_and_never_logs_token(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    secret_token = "hf_SUPER_SECRET_TOKEN_VALUE_999"
    primary, hub, tb = FakeStore(), FlakyHub(fail_times=2), TensorBoardSink(tmp_path)
    hf_sink = HuggingFaceTrackingSink(
        hub, primary, tmp_path, sync_every=2, max_retries=3, performance_keys=("mean_seconds", "peak_vram_mib")
    )
    composite = CompositeTrackingStore(
        primary,
        FakeClock(),
        sinks=[("tensorboard", tb), ("hf", hf_sink)],
        pending_path=tmp_path / DEFAULT_SINKS_PENDING_FILE,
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

    assert hub.attempts == 3 and primary.get(run.run_id).tags[HF_SYNC_COMMIT_TAG] == f"{1:040x}"
    assert hub.publications[0][0] == "guidelet/codegen-smoke"
    assert any(k.startswith("runs/events.out.tfevents.") for k in hub.files)
    assert json.loads(hub.files["metrics/quality.json"]) == {"pass_at_1": 0.75}
    assert json.loads(hub.files["metrics/performance.json"]) == {"mean_seconds": 1.2, "peak_vram_mib": 4096.0}
    assert yaml.safe_load(hub.files["config.yaml"])["name"] == "smoke"

    exhausted_hub = FlakyHub(fail_times=5, secret_in_error=secret_token)
    failing_hf = HuggingFaceTrackingSink(exhausted_hub, primary, tmp_path, sync_every=0, max_retries=2)
    comp2 = CompositeTrackingStore(
        primary,
        FakeClock(),
        sinks=[("hf", failing_hf)],
        pending_path=tmp_path / "pending2.json",
    )
    with caplog.at_level(logging.WARNING):
        comp2.terminate(run.run_id, failed=False)
    assert exhausted_hub.attempts == 2 and len(comp2.read_pending()) == 1
    assert secret_token not in caplog.text


def test_default_unconfigured_composite_has_only_mlflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in ("GX_TRACKING_TENSORBOARD", "GX_TRACKING_HF_SYNC", "GX_TRACKING_HF_SYNC_EVERY"):
        monkeypatch.delenv(var, raising=False)
    cfg = tracking_config_from_env()
    assert cfg.tensorboard is False and cfg.hf_sync is False and cfg.hf_sync_every == 0
    primary, hub = FakeStore(), FakeHub()
    store = build_composite_store(primary, tmp_path, hub)
    assert store.sinks == ()
    run = store.create("codegen", {})
    store.metrics(run.run_id, {"ok": 1.0})
    assert primary.get(run.run_id).metrics == {"ok": 1.0} and not hub.publications


def test_three_syncs_same_run_use_single_hf_branch_with_three_commits(tmp_path: Path) -> None:
    primary, hub = FakeStore(), FakeHub()
    run = primary.create("codegen", {})
    primary.params(run.run_id, {"config.module": "codegen", "config.name": "smoke"})
    sink = HuggingFaceTrackingSink(hub, primary, tmp_path, sync_every=1)
    for step_val in (0.2, 0.5, 0.8):
        primary.metrics(run.run_id, {"acc": step_val})
        sink.metrics(run.run_id, {"acc": step_val})
    branch = f"tracking-{run.run_id}"
    assert list(hub.branch_commits) == [branch] and len(hub.branch_commits[branch]) == 3
    assert primary.get(run.run_id).tags[HF_SYNC_COMMIT_TAG] == hub.branch_commits[branch][-1]


def test_stateless_replay_terminate_and_missing_run_raises_without_empty_bundle(tmp_path: Path) -> None:
    primary, hub = FakeStore(), FakeHub()
    run = primary.create("codegen", {})
    run_dir = tmp_path / run.run_id
    run_dir.mkdir(parents=True)
    (run_dir / "run_meta.json").write_text(
        json.dumps({"config": {"module": "codegen", "name": "replay-test"}}), encoding="utf-8"
    )
    primary.metrics(run.run_id, {"pass_at_1": 0.875, "latency_ms": 12.5})

    HuggingFaceTrackingSink(hub, primary, tmp_path).terminate(run.run_id, failed=False)
    assert json.loads(hub.files["metrics/quality.json"]) == {"latency_ms": 12.5, "pass_at_1": 0.875}
    assert json.loads(hub.files["metrics/performance.json"]) == {}
    assert yaml.safe_load(hub.files["config.yaml"])["name"] == "replay-test"

    empty_hub = FakeHub()
    with pytest.raises(RuntimeError, match="unavailable"):
        HuggingFaceTrackingSink(empty_hub, FakeStore(), tmp_path).terminate("deadbeef" * 4, failed=False)
    assert not empty_hub.publications


def test_corrupt_pending_file_warns_renames_and_run_succeeds(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    primary, sink = FakeStore(), FlakySink(fail_times=0)
    pending_path = tmp_path / DEFAULT_SINKS_PENDING_FILE
    pending_path.write_text("{not-valid-json", encoding="utf-8")
    composite = CompositeTrackingStore(
        primary,
        FakeClock(),
        sinks=[("s", sink)],
        pending_path=pending_path,
    )
    run = composite.create("codegen", {})
    with caplog.at_level(logging.WARNING):
        composite.metrics(run.run_id, {"acc": 1.0})
    assert primary.get(run.run_id).metrics == {"acc": 1.0} and sink.events == [("metrics", run.run_id)]
    corrupt_files = list(tmp_path.glob("tracking_sinks_pending.corrupt-*.json"))
    assert len(corrupt_files) == 1 and not pending_path.exists()
    assert any("Corrupt pending tracking file" in rec.message for rec in caplog.records)
