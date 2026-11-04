"""Append-only experiment runs with immutable lineage and explicit dirty consent."""

import argparse
import json
import os
import platform
import socket
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path

from gx.config import load_config
from gx.data import materialize, sha256_file
from gx.hub import hf_token, push_model
from gx.tracking import Tracker


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def git_state(root):
    marker = root / ".gx-source.json"
    if not (root / ".git").exists() and marker.exists():
        return json.loads(marker.read_text(encoding="utf-8"))
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root))
    return {"commit": commit, "dirty": dirty}


def machine_info(root):
    try:
        gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True
        ).strip()
        cuda = subprocess.check_output(["nvidia-smi"], text=True).split("CUDA Version:")[-1]
        cuda = cuda.split()[0]
    except (FileNotFoundError, subprocess.CalledProcessError):
        gpu, cuda = "unavailable (CPU)", "unavailable (CPU)"
    return {
        "hostname": socket.gethostname(),
        "gpu_and_driver": gpu,
        "cuda": cuda,
        "python": platform.python_version(),
        "uv_lock_sha256": sha256_file(root / "uv.lock"),
    }


def create_directory(root, config, suffix=None, now=None):
    date = (now or datetime.now(UTC)).strftime("%Y%m%d")
    name = f"{date}_{config.name}_{suffix or uuid.uuid4().hex[:6]}"
    directory = Path(root) / config.module / name
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def execute(config_path, allow_dirty=False, mlflow_run_id=None, tracker_factory=Tracker):
    root = Path.cwd()
    config = load_config(config_path)
    state = git_state(root)
    if state["dirty"] and not allow_dirty:
        raise RuntimeError("Working tree is dirty; use --allow-dirty to record dirty=true")
    dataset_path, dataset_meta = materialize(
        config.dataset, hf_token(), {"generator": f"{config.kind}-v1", "seed": config.seed}
    )
    directory = create_directory(os.environ.get("GX_RUNS_DIR", "runs"), config)
    write_json(directory / "config.json", config.model_dump())
    meta = {
        **state,
        "created_at": datetime.now(UTC).isoformat(),
        "config": config.model_dump(),
        "machine": machine_info(root),
        "dataset": dataset_meta,
        "model": config.model.model_dump() if config.model else None,
    }
    tracker = tracker_factory(config.module, mlflow_run_id)
    meta["mlflow_run_id"] = tracker.run_id
    write_json(directory / "run_meta.json", meta)
    try:
        tracker.lineage(meta, directory)
        if config.kind == "smoke":
            metrics = {"smoke_ok": 1.0}
            artifact = directory / "artifact"
            artifact.mkdir()
            write_json(artifact / "smoke.json", metrics)
        else:
            from gx.rl1.experiment import run_experiment

            metrics, artifact = run_experiment(config, dataset_path, directory, tracker)
        tracker.metrics(metrics)
        write_json(directory / "metrics.json", metrics)
        tracker.artifact(directory / "metrics.json")
        if config.hub.publish:
            repo = config.hub.repo or f"guidelet/{config.module}-{config.name}"
            revision, url = push_model(artifact, repo, tracker.run_id, meta, metrics)
            write_json(directory / "hub.json", {"revision": revision, "url": url})
            tracker.hub_url(url)
        write_json(directory / "finished.json", {"status": "FINISHED"})
    except BaseException as error:
        write_json(directory / "failed.json", {"type": type(error).__name__, "message": str(error)})
        tracker.finish(failed=True)
        raise
    tracker.finish()
    print(f"run_id={tracker.run_id}\ndirectory={directory}")
    return directory, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--mlflow-run-id")
    args = parser.parse_args()
    execute(args.config, args.allow_dirty, args.mlflow_run_id)


if __name__ == "__main__":
    main()
