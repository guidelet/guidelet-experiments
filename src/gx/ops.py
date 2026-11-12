"""Linux runner operations. Never execute config input as shell code."""

import argparse
import logging
import os
import re
import tarfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import Field

from gx.gpu import GpuBudget, GpuScheduler, GpuSnapshot
from gx.hosts import BlackoutPolicy, HostRegistry, HostSpec, load_host_registry
from gx.ports import Clock, CommandRunner, TrackingStore
from gx.validation import StrictModel

if TYPE_CHECKING:
    from gx.config import ConfigStrategy

logger = logging.getLogger(__name__)


class OpsConfig(StrictModel):
    hf_home: str = Field(default_factory=lambda: str(Path.home() / "gx/data/huggingface"))
    mlflow_ui_uri: str = "http://127.0.0.1:5000"
    default_host: str = "a6000"
    hosts_config: Path = Path("configs/hosts.yaml")


@dataclass(frozen=True)
class OpsServices:
    commands: CommandRunner
    clock: Clock
    tracking: TrackingStore
    host_registry: HostRegistry | None = None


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


def gpu_check(
    commands: CommandRunner | None = None, budget: "GpuBudget | None" = None
) -> "GpuSnapshot":
    from gx.composition import default_gpu_monitor, default_sleeper

    return GpuScheduler(default_gpu_monitor(commands), default_sleeper()).wait(
        budget or GpuBudget(vram_budget_gb=44)
    )


def _validate_host_blackout(
    spec: HostSpec,
    policy: BlackoutPolicy,
    now: datetime,
    ignore_blackout: bool,
) -> None:
    if policy.is_blocked(spec, now):
        allowed_at = policy.next_allowed(spec, now)
        if not ignore_blackout:
            raise RuntimeError(
                f"Host '{spec.name}' is in blackout window; next_allowed={allowed_at.isoformat()}"
            )
        logger.warning(
            "Bypassing blackout window on host '%s' (--ignore-blackout); next_allowed=%s",
            spec.name,
            allowed_at.isoformat(),
        )


def _check_repo_clean(
    repo: Path,
    runner_cmd: CommandRunner,
    allow_dirty: bool,
) -> bool:
    dirty = bool(runner_cmd.output(["git", "status", "--porcelain"], cwd=repo))
    if dirty and not allow_dirty:
        raise RuntimeError("Dirty deployment; pass allow_dirty explicitly")
    untracked = runner_cmd.output(
        ["git", "ls-files", "--others", "--exclude-standard"], cwd=repo
    )
    if untracked.strip():
        raise RuntimeError("Commit new files before dispatch; allow_dirty supports tracked changes")
    return dirty


def _extract_source_snapshot(
    source: Path,
    repo: Path,
    dirty: bool,
    runner_cmd: CommandRunner,
) -> None:
    archive = source / "source.tar"
    runner_cmd.output(["git", "archive", f"--output={archive}", "HEAD"], cwd=repo)
    with tarfile.open(archive) as stream:
        stream.extractall(source, filter="data")
    archive.unlink()
    if dirty:
        import shutil

        for tracked in runner_cmd.output(["git", "ls-files", "-z"], cwd=repo).split("\0"):
            if tracked and (repo / tracked).is_file():
                target = source / tracked
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(repo / tracked, target)
            elif tracked:
                (source / tracked).unlink(missing_ok=True)
    commit = runner_cmd.output(["git", "rev-parse", "HEAD"], cwd=repo).strip()
    (source / ".gx-source.json").write_text(
        __import__("json").dumps({"commit": commit, "dirty": dirty}), encoding="utf-8"
    )
    uv_out = runner_cmd.output(
        [str(Path.home() / ".local/bin/uv"), "sync", "--frozen", "--no-dev"],
        cwd=source,
    )
    if uv_out:
        print(uv_out, end="")


def _build_systemd_command(
    unit: str,
    source: Path,
    config: Path,
    run_id: str,
    settings: OpsConfig,
    tb_flag: bool,
    hf_flag: bool,
    allow_dirty: bool,
    strategy: "ConfigStrategy",
) -> list[str]:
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
        "--setenv=HF_HOME=" + settings.hf_home,
        "--setenv=GX_RUNS_DIR=" + str(Path.home() / "gx/runs"),
        "--setenv=GX_TRACKING_TENSORBOARD=" + ("true" if tb_flag else "false"),
        "--setenv=GX_TRACKING_HF_SYNC=" + ("true" if hf_flag else "false"),
    ]
    runner = ["bash", str(source / "scripts/unit_run.sh"), str(config), run_id]
    if allow_dirty:
        runner.append("--allow-dirty")
    command += strategy.wrap_runner(runner)
    return command


def launch(
    repo: Path,
    config_value: str,
    allow_dirty: bool = False,
    tracking: TrackingStore | None = None,
    commands: CommandRunner | None = None,
    ops_config: OpsConfig | None = None,
    host: str | None = None,
    ignore_blackout: bool = False,
    clock: Clock | None = None,
    host_registry: HostRegistry | None = None,
    ops_services: OpsServices | None = None,
) -> None:
    from gx.composition import default_ops_services, resolve_config_strategy_with_modules

    svc = ops_services or default_ops_services(commands, clock, tracking, host_registry)
    runner_cmd = commands or svc.commands
    active_clock = clock or svc.clock
    settings = ops_config or OpsConfig()
    repo = repo.resolve()
    target_host = host or settings.default_host
    hosts_path = (
        settings.hosts_config
        if settings.hosts_config.is_absolute()
        else (repo / settings.hosts_config if (repo / settings.hosts_config).is_file() else settings.hosts_config)
    )
    registry = host_registry or svc.host_registry or load_host_registry(hosts_path)
    spec = registry.get(target_host)
    _validate_host_blackout(spec, BlackoutPolicy(registry), active_clock.now(), ignore_blackout)
    config = checked_config(repo, config_value)
    dirty = _check_repo_clean(repo, runner_cmd, allow_dirty)

    strategy, config_path, raw = resolve_config_strategy_with_modules(repo / config)
    exp_name = strategy.experiment_name(config_path, raw)
    trk = strategy.tracking(config_path, raw)

    client = tracking if tracking is not None else svc.tracking
    run = client.create(
        exp_name, {"config": str(config), "dirty": str(dirty).lower()}
    )
    exp_id = run.experiment_id
    run_id = validate_run_id(run.run_id)
    unit = f"gx-{run_id}"
    source = Path.home() / "gx/runs/.sources" / run_id
    source.mkdir(parents=True, exist_ok=False)
    try:
        _extract_source_snapshot(source, repo, dirty, runner_cmd)
        command = _build_systemd_command(
            unit,
            source,
            config,
            run_id,
            settings,
            trk.tensorboard,
            trk.hf_sync,
            allow_dirty,
            strategy,
        )
        systemd_out = runner_cmd.output(command)
        if systemd_out:
            print(systemd_out, end="")
    except BaseException:
        client.terminate(run_id, failed=True)
        raise
    print(f"run_id={run_id}\nunit={unit}")
    print(f"MLflow={settings.mlflow_ui_uri}/#/experiments/{exp_id}/runs/{run_id}")


def status(
    run_id: str,
    tracking: TrackingStore | None = None,
    commands: CommandRunner | None = None,
    ops_services: OpsServices | None = None,
) -> None:
    from gx.composition import default_command_runner, default_store

    validate_run_id(run_id)
    runner_cmd = commands or (ops_services.commands if ops_services else default_command_runner())
    _, status_out = runner_cmd.run_unchecked(
        ["systemctl", "--user", "status", f"gx-{run_id}", "--no-pager"]
    )
    if status_out:
        print(status_out, end="")
    journal = runner_cmd.output(
        ["journalctl", "--user", "-u", f"gx-{run_id}", "-n", "100", "--no-pager"]
    )
    if journal:
        print(journal, end="")
    client = tracking or (ops_services.tracking if ops_services else default_store())
    run = client.get(run_id)
    print({"status": run.status, "metrics": run.metrics, "tags": run.tags})
    report_value = run.tags.get("baseline_report")
    if report_value:
        report = Path(report_value).resolve()
        if report.is_relative_to((Path.home() / "gx/runs/baseline").resolve()) and report.is_file():
            print(report.read_text(encoding="utf-8"))


def main() -> None:
    from gx.composition import default_ops_services

    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    launch_parser = commands.add_parser("launch")
    launch_parser.add_argument("--config", required=True)
    launch_parser.add_argument("--allow-dirty", action="store_true")
    launch_parser.add_argument("--host", default=None)
    launch_parser.add_argument("--ignore-blackout", action="store_true")
    status_parser = commands.add_parser("status")
    status_parser.add_argument("run_id")
    check_parser = commands.add_parser("gpu-check")
    check_parser.add_argument("--vram-budget-gb", type=float, default=44)
    wait_parser = commands.add_parser("gpu-wait")
    wait_parser.add_argument("--config", required=True)
    kind_parser = commands.add_parser("config-kind")
    kind_parser.add_argument("config")
    args = parser.parse_args()
    if args.command == "config-kind":
        from gx.config import classify_config

        print(classify_config(args.config))
    elif args.command == "launch":
        launch(
            Path.cwd(),
            args.config,
            args.allow_dirty,
            host=args.host,
            ignore_blackout=args.ignore_blackout,
            ops_services=default_ops_services(),
        )
    elif args.command == "status":
        status(args.run_id, ops_services=default_ops_services())
    elif args.command == "gpu-wait":
        from gx.composition import resolve_config_strategy_with_modules

        strategy, path, raw = resolve_config_strategy_with_modules(args.config)
        gpu_check(budget=strategy.gpu_budget(path, raw))
    else:
        gpu_check(budget=GpuBudget(vram_budget_gb=args.vram_budget_gb))
