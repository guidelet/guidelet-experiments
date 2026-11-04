import json
import sqlite3
import tarfile
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import yaml
from pydantic import ValidationError

from gx.backup import backup
from gx.config import Dataset, ExperimentConfig
from gx.data import make_manifest, verify_manifest
from gx.hub import freeze_dataset, push_model
from gx.run import create_directory, execute, git_state, write_json
from gx.tracking import Tracker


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
    first = create_directory(tmp_path, config, suffix="abcdef")
    write_json(first / "run_meta.json", {"immutable": True})
    with pytest.raises(FileExistsError):
        create_directory(tmp_path, config, suffix="abcdef")
    with pytest.raises(FileExistsError):
        write_json(first / "run_meta.json", {})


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
    with patch("gx.run.subprocess.check_output", side_effect=["a" * 40, " M tracked.py"]):
        assert git_state(tmp_path) == {"commit": "a" * 40, "dirty": True}


def fake_api():
    api = MagicMock()
    api.repo_info.return_value.private = True
    api.upload_folder.return_value.oid = "b" * 40
    return api


def test_smoke_full_path_mock_network(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GX_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    config = tmp_path / "smoke.yaml"
    config.write_text(yaml.safe_dump(config_value()))
    api = fake_api()
    active = SimpleNamespace(info=SimpleNamespace(run_id="c" * 32))
    with (
        patch("gx.run.git_state", return_value={"commit": "a" * 40, "dirty": True}),
        patch(
            "gx.run.machine_info",
            return_value={
                "hostname": "cpu",
                "gpu_and_driver": "CPU",
                "cuda": "CPU",
                "python": "3.12",
                "uv_lock_sha256": "d" * 64,
            },
        ),
        patch("gx.hub.HfApi", return_value=api),
        patch("gx.tracking.mlflow") as mlflow,
    ):
        mlflow.start_run.return_value = active
        with pytest.raises(RuntimeError, match="dirty"):
            execute(config)
        directory, metrics = execute(config, allow_dirty=True)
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
        assert meta["dirty"] is True
        assert metrics == {"smoke_ok": 1.0}
        mlflow.set_tags.assert_called_once_with({"dirty": "true", "gx_run_id": directory.name})
        assert mlflow.log_params.call_args.args[0]["commit"] == "a" * 40
        assert mlflow.set_tag.call_args.args[0] == "hf_url"
        api.create_repo.assert_called_once_with(
            repo_id="guidelet/codegen-smoke", repo_type="model", private=True, exist_ok=True
        )
        assert api.create_branch.call_args.kwargs["exist_ok"] is False
        assert (directory / "finished.json").exists()
        assert json.loads((directory / "hub.json").read_text())["revision"] == "b" * 40


def test_public_repo_rejected(tmp_path):
    api = fake_api()
    api.repo_info.return_value.private = False
    with pytest.raises(ValueError, match="public"):
        freeze_dataset(tmp_path, "guidelet/data", api)
    api.upload_folder.assert_not_called()


def test_freeze_generates_manifest(tmp_path):
    (tmp_path / "data.csv").write_text("x\n1\n")
    api = fake_api()

    def upload(**kwargs):
        from pathlib import Path

        frozen = Path(kwargs["folder_path"])
        assert json.loads((frozen / "manifest.json").read_text()) == make_manifest(frozen)
        return SimpleNamespace(oid="b" * 40)

    api.upload_folder.side_effect = upload
    revision, url = freeze_dataset(tmp_path, "guidelet/test", api)
    assert revision == "b" * 40 and revision in url


def test_backup_online_sqlite_and_metadata(tmp_path):
    db = tmp_path / "source.db"
    with sqlite3.connect(db) as connection:
        connection.execute("create table experiments (id integer)")
        connection.execute("insert into experiments values (1)")
    runs = tmp_path / "runs"
    run = runs / "codegen" / "one"
    run.mkdir(parents=True)
    (run / "run_meta.json").write_text('{"test": true}')
    (run / "checkpoint.safetensors").write_bytes(b"not backed up")
    api = fake_api()

    def upload(**kwargs):
        from pathlib import Path

        with tarfile.open(Path(kwargs["folder_path"]) / "metadata.tar.gz") as archive:
            assert set(archive.getnames()) == {"mlflow.db", "runs/codegen/one/run_meta.json"}
            archive.extractall(tmp_path / "restore", filter="data")
        with sqlite3.connect(tmp_path / "restore/mlflow.db") as connection:
            assert connection.execute("select id from experiments").fetchone() == (1,)
        return SimpleNamespace(oid="b" * 40)

    api.upload_folder.side_effect = upload
    _, url = backup(db, runs, api)
    assert "guidelet/mlflow-backup" in url


def test_tracker_marks_failure(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://example.invalid")
    with patch("gx.tracking.mlflow") as mlflow:
        Tracker("codegen").finish(failed=True)
        mlflow.end_run.assert_called_once_with(status="FAILED")


def test_wrong_model_repo_rejected(tmp_path):
    with pytest.raises(ValueError, match="Expected model repo"):
        push_model(tmp_path, "guidelet/wrong", "x", {"config": config_value()}, {})
