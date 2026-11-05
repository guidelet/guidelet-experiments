"""Linux runner operations. Never execute config input as shell code."""

import argparse
import os
import re
import shlex
import subprocess
import tarfile
from pathlib import Path

from gx.adapters.commands import SubprocessRunner
from gx.adapters.mlflow import MlflowTrackingStore
from gx.ports import CommandRunner, TrackingStore


def checked_config(repo: Path, value: str) -> Path:
    root = (repo / "configs").resolve()
    path = (repo / value).resolve()
    if not path.is_relative_to(root) or path.suffix not in {".yaml", ".yml"}:
        raise ValueError("config must be a YAML file inside configs/")
    if not path.is_file():
        raise ValueError("config does not exist")
    return path.relative_to(repo.resolve())


def validate_run_id(value: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{32}", value):
        raise ValueError("Expected a 32-character MLflow run ID")
    return value


def gpu_check(commands: CommandRunner | None = None) -> None:
    commands = commands or SubprocessRunner()
    query = commands.output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used",
            "--format=csv,noheader,nounits",
        ],
    )
    rows = [line.split(",") for line in query.strip().splitlines()]
    if len(rows) != 1 or "A6000" not in rows[0][0]:
        raise RuntimeError("Expected exactly one RTX A6000")
    _, total, used = rows[0]
    processes = commands.output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]
    ).strip()
    if processes or float(used) > 1024 or float(total) - float(used) < 44000:
        raise RuntimeError("GPU busy or insufficient free memory; refusing overlapping execution")


def launch(
    repo: Path, config_value: str, allow_dirty: bool = False, tracking: TrackingStore | None = None
) -> None:
    repo = repo.resolve()
    config = checked_config(repo, config_value)
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=repo))
    if dirty and not allow_dirty:
        raise RuntimeError("Dirty deployment; pass allow_dirty explicitly")
    untracked = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard"], cwd=repo, text=True
    )
    if untracked.strip():
        raise RuntimeError("Commit new files before dispatch; allow_dirty supports tracked changes")
    import yaml

    queue = (
        yaml.safe_load((repo / config).read_text(encoding="utf-8")).get("kind") == "baseline-queue"
    )
    if queue:
        from gx.baseline.queue import QueueConfig

        QueueConfig.model_validate(yaml.safe_load((repo / config).read_text(encoding="utf-8")))
    else:
        gpu_check()
    # An immutable source copy prevents a later deploy from changing an active run.
    client = tracking or MlflowTrackingStore(os.environ["MLFLOW_TRACKING_URI"])
    module = config.parts[1]
    run = client.create(
        "baseline-queue" if queue else module, {"config": str(config), "dirty": str(dirty).lower()}
    )
    exp_id = run.experiment_id
    run_id = validate_run_id(run.run_id)
    unit = f"gx-{run_id}"
    source = Path.home() / "gx/runs/.sources" / run_id
    source.mkdir(parents=True, exist_ok=False)
    try:
        archive = source / "source.tar"
        with archive.open("wb") as stream:
            subprocess.run(["git", "archive", "HEAD"], cwd=repo, stdout=stream, check=True)
        with tarfile.open(archive) as stream:
            stream.extractall(source, filter="data")
        archive.unlink()
        # Copy tracked dirty changes only when explicitly requested; retain full git lineage.
        if dirty:
            import shutil

            for tracked in (
                subprocess.check_output(["git", "ls-files", "-z"], cwd=repo).decode().split("\0")
            ):
                if tracked and (repo / tracked).is_file():
                    target = source / tracked
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(repo / tracked, target)
                elif tracked:
                    (source / tracked).unlink(missing_ok=True)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
        (source / ".gx-source.json").write_text(
            __import__("json").dumps({"commit": commit, "dirty": dirty}), encoding="utf-8"
        )
        subprocess.run(
            [str(Path.home() / ".local/bin/uv"), "sync", "--frozen", "--no-dev"],
            cwd=source,
            check=True,
        )
        command = [
            "systemd-run",
            "--user",
            f"--unit={unit}",
            f"--working-directory={source}",
            "--property=Type=exec",
            "--property=RemainAfterExit=yes",
            "--property=UMask=0077",
            "--property=StandardOutput=journal",
            "--property=StandardError=journal",
            "--setenv=MLFLOW_TRACKING_URI=" + os.environ["MLFLOW_TRACKING_URI"],
            "--setenv=HF_TOKEN_PATH=" + str(Path.home() / ".secrets/hf_token"),
            "--setenv=HF_HOME=" + str(Path.home() / "gx/data/huggingface"),
            "--setenv=GX_RUNS_DIR=" + str(Path.home() / "gx/runs"),
        ]
        runner = ["bash", str(source / "scripts/unit_run.sh"), str(config), run_id]
        if allow_dirty:
            runner.append("--allow-dirty")
        if queue:
            # The lingering user manager may predate Docker group membership.
            # sg uses the already granted group without restarting any other unit.
            command += ["sg", "docker", "-c", shlex.join(runner)]
        else:
            command += runner
        subprocess.run(command, check=True)
    except BaseException:
        client.terminate(run_id, failed=True)
        raise
    print(f"run_id={run_id}\nunit={unit}")
    print(f"MLflow=http://127.0.0.1:5000/#/experiments/{exp_id}/runs/{run_id}")


def status(run_id: str, tracking: TrackingStore | None = None) -> None:
    validate_run_id(run_id)
    subprocess.run(["systemctl", "--user", "status", f"gx-{run_id}", "--no-pager"], check=False)
    subprocess.run(
        ["journalctl", "--user", "-u", f"gx-{run_id}", "-n", "100", "--no-pager"], check=True
    )
    client = tracking or MlflowTrackingStore(os.environ["MLFLOW_TRACKING_URI"])
    run = client.get(run_id)
    print({"status": run.status, "metrics": run.metrics, "tags": run.tags})
    report_value = run.tags.get("baseline_report")
    if report_value:
        report = Path(report_value).resolve()
        if report.is_relative_to((Path.home() / "gx/runs/baseline").resolve()) and report.is_file():
            print(report.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    launch_parser = commands.add_parser("launch")
    launch_parser.add_argument("--config", required=True)
    launch_parser.add_argument("--allow-dirty", action="store_true")
    status_parser = commands.add_parser("status")
    status_parser.add_argument("run_id")
    commands.add_parser("gpu-check")
    args = parser.parse_args()
    if args.command == "launch":
        launch(Path.cwd(), args.config, args.allow_dirty)
    elif args.command == "status":
        status(args.run_id)
    else:
        gpu_check()
