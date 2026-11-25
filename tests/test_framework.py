import json
import sqlite3
import tarfile
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from gx.adapters.runtime import LocalRuntime
from gx.backup import backup
from gx.config import Dataset, ExperimentConfig
from gx.data import make_manifest, verify_manifest
from gx.hub import freeze_dataset, push_model
from gx.run import create_directory, execute, write_json
from gx.tracking import Tracker
from tests.fakes import FakeClock, FakeHub, FakeStorage, FakeStore, services
from tests.test_ops import FakeCommands


def config_value():
    return {
        "module": "codegen",
        "name": "smoke",
        "kind": "smoke",
        "dataset": {"source": "synthetic"},
        "hub": {"publish": True},
    }


@pytest.mark.parametrize("change", ["missing", "extra", "nested"])
def test_strict_config(change):
    value = config_value()
    if change == "missing":
        del value["dataset"]
    elif change == "extra":
        value["typo"] = 1
    else:
        value["dataset"]["typo"] = 1
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(value)


@pytest.mark.parametrize("revision", ["main", "v1", "a" * 39, "INVALID"])
def test_dataset_requires_revision_sha(revision):
    with pytest.raises(ValidationError):
        Dataset(source="hf", repo="guidelet/data", revision=revision)


def test_no_overwrite(tmp_path):
    config = ExperimentConfig.model_validate(config_value())
    storage = FakeStorage()
    clock = FakeClock()
    first = create_directory(tmp_path, config, storage=storage, clock=clock, suffix="abcdef")
    write_json(first / "run_meta.json", {"immutable": True}, storage=storage)
    with pytest.raises(FileExistsError):
        create_directory(tmp_path, config, storage=storage, clock=clock, suffix="abcdef")
    with pytest.raises(FileExistsError):
        write_json(first / "run_meta.json", {}, storage=storage)


def test_dataset_hash(tmp_path):
    file = tmp_path / "data.txt"
    file.write_bytes(b"abc")
    manifest = make_manifest(tmp_path)
    assert make_manifest(tmp_path) == manifest
    file.write_bytes(b"abd")
    assert make_manifest(tmp_path)["sha256"] != manifest["sha256"]
    with pytest.raises(ValueError):
        verify_manifest(tmp_path, manifest)


def test_git_dirty_flag(tmp_path):
    runtime = LocalRuntime(FakeCommands("a" * 40, " M tracked.py"))
    assert runtime.git_state(tmp_path) == {"commit": "a" * 40, "dirty": True}


def test_smoke_full_path_mock_network(tmp_path):
    config = tmp_path / "smoke.yaml"
    config.write_text(yaml.safe_dump(config_value()))
    deps, store, hub = services(tmp_path, dirty=True)
    with pytest.raises(RuntimeError, match="dirty"):
        execute(config, services=deps)
    directory, metrics = execute(config, allow_dirty=True, services=deps)
    meta = json.loads((directory / "run_meta.json").read_text())
    assert {
        "commit",
        "dirty",
        "config",
        "machine",
        "dataset",
        "model",
        "mlflow_run_id",
    } <= meta.keys()
    run = store.get(meta["mlflow_run_id"])
    assert meta["dirty"] is True and run.tags["dirty"] == "true"
    assert run.params["commit"] == "a" * 40
    assert metrics == {"smoke_ok": 1.0}
    assert "hf_url" in run.tags
    assert hub.publications[0][:2] == ("guidelet/codegen-smoke", "model")
    assert run.run_id in hub.records
    assert (directory / "finished.json").exists()
    assert json.loads((directory / "hub.json").read_text())["revision"] == "b" * 40


def test_public_repo_rejected(tmp_path):
    hub = FakeHub()
    hub.public = True
    with pytest.raises(ValueError, match="public"):
        freeze_dataset(tmp_path, "guidelet/data", hub)
    assert not hub.publications


def test_freeze_generates_manifest(tmp_path):
    (tmp_path / "data.csv").write_text("x\n1\n")
    hub = FakeHub()
    revision, url = freeze_dataset(tmp_path, "guidelet/test", hub)
    assert revision == "b" * 40 and revision in url
    manifest = json.loads(hub.files["manifest.json"])
    assert manifest == make_manifest(tmp_path)


def test_backup_online_sqlite_and_metadata(tmp_path):
    import io
    from contextlib import closing

    db = tmp_path / "source.db"
    with closing(sqlite3.connect(db)) as connection:
        connection.execute("create table experiments (id integer)")
        connection.execute("insert into experiments values (1)")
        connection.commit()
    runs = tmp_path / "runs"
    run = runs / "codegen" / "one"
    run.mkdir(parents=True)
    (run / "run_meta.json").write_text('{"test": true}')
    (run / "checkpoint.safetensors").write_bytes(b"not backed up")
    hub = FakeHub()
    _, url = backup(db, runs, hub)
    with tarfile.open(fileobj=io.BytesIO(hub.files["metadata.tar.gz"])) as archive:
        assert set(archive.getnames()) == {"mlflow.db", "runs/codegen/one/run_meta.json"}
        archive.extractall(tmp_path / "restore", filter="data")
    with closing(sqlite3.connect(tmp_path / "restore/mlflow.db")) as connection:
        assert connection.execute("select id from experiments").fetchone() == (1,)
    assert "guidelet/mlflow-backup" in url


def test_tracker_marks_failure():
    store = FakeStore()
    tracker = Tracker("codegen", store)
    tracker.finish(failed=True)
    assert store.get(tracker.run_id).status == "FAILED"


def test_wrong_model_repo_rejected(tmp_path):
    with pytest.raises(ValueError, match="Expected model repo"):
        push_model(tmp_path, "guidelet/wrong", "x", {"config": config_value()}, {}, FakeHub())


def test_executor_registry_defaults_and_rejects_duplicate(tmp_path):
    from gx.composition import default_ops_services
    from gx.hosts import HostRegistry, HostSpec
    from gx.hub import run_repo_name
    from gx.registry import Registry
    from gx.run import ExecutorRegistry, SmokeRun, default_executor_registry
    from tests.fakes import FakeClock

    generic: Registry[int] = Registry()
    generic.register("alpha", 1)
    generic.register("beta", 2)
    assert generic.get("alpha") == 1
    assert generic.names() == ["alpha", "beta"]
    with pytest.raises(ValueError, match="Already registered"):
        generic.register("alpha", 3)
    with pytest.raises(ValueError, match="Unknown registered entry"):
        generic.get("missing")

    assert run_repo_name("codegen", "smoke") == "guidelet/codegen-smoke"

    host_reg = HostRegistry()
    host_reg.register(HostSpec(name="local", disk_margin_gb=5))
    ops_svc = default_ops_services(
        commands=FakeCommands(),
        clock=FakeClock(),
        tracking=FakeStore(),
        host_registry=host_reg,
    )
    assert ops_svc.host_registry is host_reg

    registry = default_executor_registry()
    assert set(registry.factories) == {
        "smoke",
        "rl1",
        "rl1-diagnostic",
        "rl1-learner-eval",
        "rl1-pfa-sim",
        "rl1-gd5",
        "baseline",
    }
    deps, _, _ = services(tmp_path)
    smoke_cfg = ExperimentConfig.model_validate(config_value())
    assert isinstance(registry.create(smoke_cfg, deps), SmokeRun)
    rl1_cfg = ExperimentConfig.model_validate(
        yaml.safe_load(Path("configs/rl1/synthetic.yaml").read_text(encoding="utf-8"))
    )
    diag_cfg = ExperimentConfig.model_validate(
        yaml.safe_load(
            Path("configs/rl1/diagnose-prior-failures.yaml").read_text(encoding="utf-8")
        )
    )
    eval_cfg = ExperimentConfig.model_validate(
        yaml.safe_load(Path("configs/rl1/learner-eval.yaml").read_text(encoding="utf-8"))
    )
    pfa_sim_cfg = ExperimentConfig.model_validate(
        yaml.safe_load(Path("configs/rl1/pfa-sim.yaml").read_text(encoding="utf-8"))
    )
    from gx.rl1.experiment import RL1DiagnosticRun, RL1Run
    from gx.rl1.learner_eval import RL1LearnerEvalRun
    from gx.rl1.pfa_sim import RL1PfaSimRun

    assert isinstance(registry.create(rl1_cfg, deps), RL1Run)
    assert isinstance(registry.create(diag_cfg, deps), RL1DiagnosticRun)
    assert isinstance(registry.create(eval_cfg, deps), RL1LearnerEvalRun)
    assert isinstance(registry.create(pfa_sim_cfg, deps), RL1PfaSimRun)
    with pytest.raises(ValueError, match="Duplicate executor"):
        registry.register("smoke", lambda c, s: SmokeRun(s))
    empty = ExecutorRegistry()
    with pytest.raises(ValueError, match="Unknown executor"):
        empty.create(smoke_cfg, deps)
