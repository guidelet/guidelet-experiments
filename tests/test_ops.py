import io
import shlex
import tarfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
import yaml

from gx.adapters.gpu import NvidiaGpuMonitor
from gx.gpu import GpuBudget
from gx.ops import (
    OpsConfig,
    OpsServices,
    checked_config,
    gpu_check,
    launch,
    status,
    validate_run_id,
)
from tests.fakes import FakeClock, FakeSleeper, FakeStore

ALLOWED_CLOCK = FakeClock(datetime(2026, 11, 11, 20, 0, 0, tzinfo=ZoneInfo("Asia/Ho_Chi_Minh")))


class FakeCommands:
    def __init__(self, *outputs: str, unchecked_rc: int = 0) -> None:
        self.outputs = iter(outputs)
        self.unchecked_rc = unchecked_rc
        self.calls: list[tuple[list[str], Path | None]] = []

    def output(self, args: list[str], cwd: Path | None = None) -> str:
        self.calls.append((args, cwd))
        if len(args) >= 3 and args[:2] == ["git", "archive"]:
            archive_path = Path(args[2].removeprefix("--output="))
            with tarfile.open(archive_path, mode="w") as archive:
                data = b"kind: smoke\n"
                info = tarfile.TarInfo("README.md")
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
            return ""
        return next(self.outputs, "")

    def run_unchecked(self, args: list[str], cwd: Path | None = None) -> tuple[int, str]:
        self.calls.append((args, cwd))
        return self.unchecked_rc, next(self.outputs, "")


@pytest.mark.parametrize("value", ["../secret.yaml", "/tmp/x.yaml", "configs/x.sh"])
def test_config_rejects_unsafe_paths(tmp_path, value):
    with pytest.raises(ValueError):
        checked_config(tmp_path, value)


def test_config_accepts_existing_yaml(tmp_path):
    target = tmp_path / "configs/codegen/smoke.yaml"
    target.parent.mkdir(parents=True)
    target.write_text("kind: smoke")
    assert checked_config(tmp_path, "configs/codegen/smoke.yaml") == target.relative_to(tmp_path)


@pytest.mark.parametrize("value", ["abc; touch /tmp/x", "../run", "A" * 32])
def test_run_id_rejects_injection(value):
    with pytest.raises(ValueError):
        validate_run_id(value)


def test_gpu_free():
    result = gpu_check(
        NvidiaGpuMonitor(FakeCommands("RTX A6000, 49140, 49120", "")), FakeSleeper()
    )
    assert result.free_mib == 49120


def test_gpu_unknown_process_is_not_a_rejection():
    result = gpu_check(
        NvidiaGpuMonitor(FakeCommands("RTX A6000, 49140, 20289", "534953")),
        FakeSleeper(),
        GpuBudget(vram_budget_gb=17),
    )
    assert result.compute_pids == (534953,)


def test_gpu_wrong_device():
    with pytest.raises(RuntimeError):
        gpu_check(
            NvidiaGpuMonitor(FakeCommands("RTX 4090, 24000, 23000")), FakeSleeper()
        )


def test_ops_launch_and_status_use_command_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    repo = tmp_path / "repo"
    config_rel = Path("configs/codegen/smoke.yaml")
    config_file = repo / config_rel
    config_file.parent.mkdir(parents=True)
    config_file.write_text(
        yaml.safe_dump(
            {
                "module": "codegen",
                "name": "smoke",
                "kind": "smoke",
                "dataset": {"source": "synthetic"},
            }
        ),
        encoding="utf-8",
    )
    store = FakeStore()
    cmds = FakeCommands("", "", "a" * 40 + "\n")
    svc = OpsServices(commands=cmds, clock=ALLOWED_CLOCK, tracking=store)
    launch(repo, "configs/codegen/smoke.yaml", ops_services=svc)
    run_id = store.list_runs()[-1].run_id
    source = home / "gx/runs/.sources" / run_id
    expected_systemd = [
        "systemd-run",
        "--user",
        f"--unit=gx-{run_id}",
        f"--working-directory={source}",
        "--property=Type=exec",
        "--property=RemainAfterExit=yes",
        "--property=UMask=0077",
        "--property=StandardOutput=journal",
        "--property=StandardError=journal",
        "--setenv=MLFLOW_TRACKING_URI=http://127.0.0.1:5000",
        "--setenv=HF_TOKEN_PATH=" + str(home / ".secrets/hf_token"),
        "--setenv=HF_HOME=" + str(home / "gx/data/huggingface"),
        "--setenv=GX_RUNS_DIR=" + str(home / "gx/runs"),
        "--setenv=GX_TRACKING_TENSORBOARD=false",
        "--setenv=GX_TRACKING_HF_SYNC=false",
        "bash",
        str(source / "scripts/unit_run.sh"),
        str(config_rel),
        run_id,
    ]
    assert cmds.calls == [
        (["git", "status", "--porcelain"], repo.resolve()),
        (["git", "ls-files", "--others", "--exclude-standard"], repo.resolve()),
        (["git", "archive", f"--output={source / 'source.tar'}", "HEAD"], repo.resolve()),
        (["git", "rev-parse", "HEAD"], repo.resolve()),
        ([str(home / ".local/bin/uv"), "sync", "--frozen", "--no-dev"], source),
        (expected_systemd, None),
    ]
    out = capsys.readouterr().out
    assert f"MLflow=http://127.0.0.1:5000/#/experiments/codegen/runs/{run_id}" in out

    status_cmds = FakeCommands("active\n", "logs\n")
    status(run_id, ops_services=OpsServices(commands=status_cmds, clock=ALLOWED_CLOCK, tracking=store))
    assert status_cmds.calls == [
        (["systemctl", "--user", "status", f"gx-{run_id}", "--no-pager"], None),
        (["journalctl", "--user", "-u", f"gx-{run_id}", "-n", "100", "--no-pager"], None),
    ]


def test_ops_launch_queue_uses_sg_and_dirty_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    repo = tmp_path / "repo"
    config_rel = Path("configs/baseline/queue.yaml")
    config_file = repo / config_rel
    config_file.parent.mkdir(parents=True)
    config_file.write_text(
        Path("configs/baseline/queue.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    store = FakeStore()
    cmds = FakeCommands(" M configs/baseline/queue.yaml\n", "", "configs/baseline/queue.yaml\0", "b" * 40)
    custom_ops = OpsConfig(hf_home="/custom/hf", mlflow_ui_uri="http://127.0.0.1:6000")
    svc = OpsServices(commands=cmds, clock=ALLOWED_CLOCK, tracking=store)
    launch(
        repo,
        "configs/baseline/queue.yaml",
        ops_services=svc,
        allow_dirty=True,
        ops_config=custom_ops,
    )
    run_id = store.list_runs()[-1].run_id
    source = home / "gx/runs/.sources" / run_id
    runner = ["bash", str(source / "scripts/unit_run.sh"), str(config_rel), run_id, "--allow-dirty"]
    systemd_call = cmds.calls[-1][0]
    assert "--setenv=HF_HOME=/custom/hf" in systemd_call
    assert systemd_call[-4:] == ["sg", "docker", "-c", shlex.join(runner)]
    assert any(call[0] == ["git", "ls-files", "-z"] for call in cmds.calls)


def test_ops_status_prints_stdout_on_nonzero_returncode_and_launch_prints_command_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    repo = tmp_path / "repo"
    config_file = repo / "configs/codegen/smoke.yaml"
    config_file.parent.mkdir(parents=True)
    config_file.write_text(
        yaml.safe_dump(
            {
                "module": "codegen",
                "name": "smoke",
                "kind": "smoke",
                "dataset": {"source": "synthetic"},
            }
        ),
        encoding="utf-8",
    )
    store = FakeStore()
    launch_cmds = FakeCommands("", "", "a" * 40 + "\n", "Resolved 42 packages\n", "Running as unit: gx.service\n")
    svc = OpsServices(commands=launch_cmds, clock=ALLOWED_CLOCK, tracking=store)
    launch(
        repo,
        "configs/codegen/smoke.yaml",
        ops_services=svc,
    )
    launch_out = capsys.readouterr().out
    assert "Resolved 42 packages" in launch_out
    assert "Running as unit: gx.service" in launch_out

    run_id = store.list_runs()[-1].run_id
    status_cmds = FakeCommands(
        "Active: inactive (dead)\n", "Journal line 1\n", unchecked_rc=3
    )
    status(run_id, ops_services=OpsServices(commands=status_cmds, clock=ALLOWED_CLOCK, tracking=store))
    status_out = capsys.readouterr().out
    assert "Active: inactive (dead)" in status_out
    assert "Journal line 1" in status_out
