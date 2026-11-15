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
from gx.ports import Clock, CommandRunner, GpuMonitor, Json, Sleeper, TrackingStore
from gx.serving_env import ServingPlan, StorageCachePaths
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
    gpu_monitor: GpuMonitor,
    sleeper: Sleeper,
    budget: "GpuBudget | None" = None,
) -> "GpuSnapshot":
    return GpuScheduler(gpu_monitor, sleeper).wait(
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


def serving_plan_from_strategy(
    strategy: "ConfigStrategy",
    config_path: Path,
    raw: Json,
) -> ServingPlan:
    root = strategy.storage_root(config_path, raw)
    cache_paths = StorageCachePaths.from_storage_root(root) if root is not None else None
    return ServingPlan(
        kind_name=strategy.kind_name,
        requires_serving=strategy.requires_serving_env,
        cache_paths=cache_paths,
    )


def serving_plan_for_config(config_value: str | Path) -> ServingPlan:
    from gx.composition import resolve_config_strategy_with_modules

    strategy, config_path, raw = resolve_config_strategy_with_modules(config_value)
    return serving_plan_from_strategy(strategy, config_path, raw)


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
    plan: ServingPlan,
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
    ]
    if plan.kind_name == "module":
        if plan.cache_paths is not None:
            for key, value in plan.cache_paths.env_vars().items():
                command.append(f"--setenv={key}={value}")
    else:
        command.append("--setenv=HF_HOME=" + settings.hf_home)
    command += [
        "--setenv=GX_RUNS_DIR=" + str(Path.home() / "gx/runs"),
        "--setenv=GX_TRACKING_TENSORBOARD=" + ("true" if tb_flag else "false"),
        "--setenv=GX_TRACKING_HF_SYNC=" + ("true" if hf_flag else "false"),
    ]
    runner = ["bash", str(source / "scripts/unit_run.sh"), str(config), run_id]
    if allow_dirty:
        runner.append("--allow-dirty")
    command += strategy.wrap_runner(runner)
    return command


def _resolve_and_validate_host(
    repo: Path,
    settings: OpsConfig,
    host: str | None,
    ops_services: OpsServices,
    ignore_blackout: bool,
) -> HostSpec:
    target_host = host or settings.default_host
    hosts_path = (
        settings.hosts_config
        if settings.hosts_config.is_absolute()
        else (repo / settings.hosts_config if (repo / settings.hosts_config).is_file() else settings.hosts_config)
    )
    registry = ops_services.host_registry or load_host_registry(hosts_path)
    spec = registry.get(target_host)
    _validate_host_blackout(spec, BlackoutPolicy(registry), ops_services.clock.now(), ignore_blackout)
    return spec


def _launch_systemd_run(
    source: Path,
    repo: Path,
    config: Path,
    run_id: str,
    unit: str,
    dirty: bool,
    allow_dirty: bool,
    settings: OpsConfig,
    trk: object,
    strategy: "ConfigStrategy",
    plan: ServingPlan,
    runner_cmd: CommandRunner,
    client: TrackingStore,
) -> None:
    source.mkdir(parents=True, exist_ok=False)
    try:
        _extract_source_snapshot(source, repo, dirty, runner_cmd)
        command = _build_systemd_command(
            unit,
            source,
            config,
            run_id,
            settings,
            getattr(trk, "tensorboard", False),
            getattr(trk, "hf_sync", False),
            allow_dirty,
            strategy,
            plan,
        )
        systemd_out = runner_cmd.output(command)
        if systemd_out:
            print(systemd_out, end="")
    except BaseException:
        client.terminate(run_id, failed=True)
        raise


def launch(
    repo: Path,
    config_value: str,
    ops_services: OpsServices,
    allow_dirty: bool = False,
    ops_config: OpsConfig | None = None,
    host: str | None = None,
    ignore_blackout: bool = False,
) -> None:
    from gx.composition import resolve_config_strategy_with_modules

    settings = ops_config or OpsConfig()
    repo = repo.resolve()
    _resolve_and_validate_host(repo, settings, host, ops_services, ignore_blackout)
    config = checked_config(repo, config_value)
    dirty = _check_repo_clean(repo, ops_services.commands, allow_dirty)

    strategy, config_path, raw = resolve_config_strategy_with_modules(repo / config)
    plan = serving_plan_from_strategy(strategy, config_path, raw)
    exp_name = strategy.experiment_name(config_path, raw)
    trk = strategy.tracking(config_path, raw)

    run = ops_services.tracking.create(
        exp_name, {"config": str(config), "dirty": str(dirty).lower()}
    )
    exp_id = run.experiment_id
    run_id = validate_run_id(run.run_id)
    unit = f"gx-{run_id}"
    source = Path.home() / "gx/runs/.sources" / run_id
    _launch_systemd_run(
        source,
        repo,
        config,
        run_id,
        unit,
        dirty,
        allow_dirty,
        settings,
        trk,
        strategy,
        plan,
        ops_services.commands,
        ops_services.tracking,
    )
    print(f"run_id={run_id}\nunit={unit}")
    print(f"MLflow={settings.mlflow_ui_uri}/#/experiments/{exp_id}/runs/{run_id}")


def status(
    run_id: str,
    ops_services: OpsServices,
) -> None:
    validate_run_id(run_id)
    runner_cmd = ops_services.commands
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
    client = ops_services.tracking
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
    serving_parser = commands.add_parser("serving-env")
    serving_parser.add_argument("config")
    args = parser.parse_args()
    if args.command == "config-kind":
        from gx.config import classify_config

        print(classify_config(args.config))
    elif args.command == "serving-env":
        print(serving_plan_for_config(args.config).format_lines())
    elif args.command == "launch":
        from gx.composition import wire_ops_launch

        wire_ops_launch(
            Path.cwd(),
            args.config,
            args.allow_dirty,
            host=args.host,
            ignore_blackout=args.ignore_blackout,
        )
    elif args.command == "status":
        from gx.composition import wire_ops_status

        wire_ops_status(args.run_id)
    elif args.command == "gpu-wait":
        from gx.composition import wire_ops_gpu_wait

        wire_ops_gpu_wait(args.config)
    else:
        from gx.composition import wire_ops_gpu_check

        wire_ops_gpu_check(budget=GpuBudget(vram_budget_gb=args.vram_budget_gb))


if __name__ == "__main__":
    main()
