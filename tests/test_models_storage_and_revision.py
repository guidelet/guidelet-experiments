"""Tests for S1 (storage_root cache routing), S2 (disk space guard), and S3 (revision tags & lock)."""

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from pydantic import ValidationError

import gx.adapters.baseline_hf as bl_hf_mod
from gx.adapters.baseline_hf import BaselineHF, ModuleHF
from gx.adapters.baseline_serving import ManagedVllm, serving_process_env
from gx.adapters.storage import disk_free_bytes
from gx.baseline.queue import QueueEntry, _prepare_model_weights
from gx.composition import (
    build_module_runner,
    default_baseline_queue_services,
    default_model_source,
)
from gx.config import resolve_config_strategy
from gx.framework.leaderboard import build_leaderboard
from gx.framework.models import load_model_registry
from gx.framework.runner import ModuleRegistry, ModuleRunner, ModuleRunSpec, ModuleSpec
from gx.hosts import HostSpec, load_host_registry
from gx.modules.m2_pilot import register as register_m2_pilot
from gx.ops import OpsConfig, OpsServices, launch, serving_plan_for_config
from gx.ports import GpuSnapshot, Json, Metrics, ServingInference, ServingProvider, Tracking
from gx.run import Services
from gx.serving_env import StorageCachePaths
from tests.fakes import FakeClock, FakeStore, services

_GIB = 1024**3
_ALLOWED_CLOCK = FakeClock(datetime(2026, 11, 15, 6, 0, tzinfo=UTC))


class _LaunchCommands:
    def __init__(self, *outputs: str) -> None:
        self._outputs = list(outputs)
        self.calls: list[tuple[list[str], Path | None]] = []

    def output(self, args: list[str], cwd: Path | None = None) -> str:
        self.calls.append((list(args), cwd))
        if len(args) >= 3 and args[:2] == ["git", "archive"]:
            archive_path = Path(args[2].removeprefix("--output="))
            with tarfile.open(archive_path, mode="w") as archive:
                data = b"kind: module\n"
                info = tarfile.TarInfo("README.md")
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
            return ""
        return self._outputs.pop(0) if self._outputs else ""

    def run_unchecked(self, args: list[str], cwd: Path | None = None) -> tuple[int, str]:
        self.calls.append((list(args), cwd))
        return 0, ""


def _fake_model_info(
    sha: str,
    *,
    siblings: tuple[tuple[str, int | None], ...] = (),
) -> SimpleNamespace:
    return SimpleNamespace(
        sha=sha,
        gated=False,
        siblings=[SimpleNamespace(rfilename=name, size=sz) for name, sz in siblings],
        card_data={"license": "apache-2.0"},
    )


def test_s1_serving_plan_detects_nested_models_serving_and_ops_launch_uses_storage_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")

    smoke_plan = serving_plan_for_config("configs/m2_pilot/smoke_qwen3_coder_30b.yaml")
    assert smoke_plan.kind_name == "module"
    assert smoke_plan.requires_serving is True
    assert smoke_plan.cache_paths is not None
    assert smoke_plan.cache_paths.env_vars() == {
        "HF_HOME": "/mnt/thanhkhoi/gx-baseline/huggingface",
        "HF_HUB_CACHE": "/mnt/thanhkhoi/gx-baseline/huggingface/hub",
        "HF_XET_CACHE": "/mnt/thanhkhoi/gx-baseline/huggingface/xet",
        "TMPDIR": "/mnt/thanhkhoi/gx-baseline/tmp",
        "UV_CACHE_DIR": "/mnt/thanhkhoi/gx-baseline/uv-cache",
    }

    for cfg_path in (
        "configs/m2_pilot/pilot.yaml",
        "configs/m2_pilot/smoke_qwen3_coder_30b.yaml",
        "configs/m1/smoke.yaml",
        "configs/baseline/queue.yaml",
        "configs/smoke/pause_resume.yaml",
    ):
        strategy, _, _ = resolve_config_strategy(cfg_path)
        wrapped = strategy.wrap_runner(["bash", "x.sh"])
        plan = serving_plan_for_config(cfg_path)
        assert plan.requires_serving is (wrapped[0] == "sg")

    non_serving_raw = yaml.safe_load(
        Path("configs/smoke/pause_resume.yaml").read_text(encoding="utf-8")
    )
    non_serving_raw["storage_root"] = str(tmp_path / "fast-disk")
    non_serving_cfg = tmp_path / "non_serving.yaml"
    non_serving_cfg.write_text(yaml.safe_dump(non_serving_raw), encoding="utf-8")
    for cfg_arg, expected_serving in (
        ("configs/m2_pilot/smoke_qwen3_coder_30b.yaml", "true"),
        ("configs/m1/smoke.yaml", "true"),
        (str(non_serving_cfg), "false"),
    ):
        cli_proc = subprocess.run(
            [sys.executable, "-m", "gx.ops", "serving-env", cfg_arg],
            capture_output=True,
            text=True,
            check=True,
        )
        parsed = dict(
            line.split("=", 1)
            for line in cli_proc.stdout.strip().splitlines()
            if "=" in line
        )
        assert parsed["kind_name"] == "module"
        assert parsed["requires_serving"] == expected_serving
        assert parsed["hf_hub_cache"].endswith("/huggingface/hub") or parsed[
            "hf_hub_cache"
        ].endswith("\\huggingface\\hub")

    repo = tmp_path / "repo"
    for rel in ("configs/hosts.yaml", "configs/models.yaml", "configs/m2_pilot/smoke_qwen3_coder_30b.yaml"):
        dst = repo / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(Path(rel).read_text(encoding="utf-8"), encoding="utf-8")

    store = FakeStore()
    cmds = _LaunchCommands("", "", "a" * 40 + "\n")
    custom_ops = OpsConfig(hf_home="/should/not/be/used/hf")
    svc = OpsServices(commands=cmds, clock=_ALLOWED_CLOCK, tracking=store)
    launch(
        repo,
        "configs/m2_pilot/smoke_qwen3_coder_30b.yaml",
        ops_services=svc,
        ops_config=custom_ops,
        ignore_blackout=True,
    )
    systemd_call = cmds.calls[-1][0]
    assert "--setenv=HF_HOME=/mnt/thanhkhoi/gx-baseline/huggingface" in systemd_call
    assert "--setenv=HF_HUB_CACHE=/mnt/thanhkhoi/gx-baseline/huggingface/hub" in systemd_call
    assert "--setenv=HF_XET_CACHE=/mnt/thanhkhoi/gx-baseline/huggingface/xet" in systemd_call
    assert "--setenv=TMPDIR=/mnt/thanhkhoi/gx-baseline/tmp" in systemd_call
    assert "--setenv=UV_CACHE_DIR=/mnt/thanhkhoi/gx-baseline/uv-cache" in systemd_call
    assert all("/should/not/be/used/hf" not in arg for arg in systemd_call)
    assert all("gx/data/huggingface" not in arg for arg in systemd_call)
    assert systemd_call[-4] == "sg" and systemd_call[-3] == "docker"


def test_s1_unit_run_sh_delegates_serving_env_and_wires_vllm_and_hf_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unit_sh = Path("scripts/unit_run.sh").read_text(encoding="utf-8")
    assert "gx-ops serving-env" in unit_sh
    assert "export HF_HUB_CACHE=" in unit_sh
    assert "export HF_XET_CACHE=" in unit_sh
    assert "yaml.safe_load" not in unit_sh

    storage_root = tmp_path / "fast-disk"
    cache_paths = StorageCachePaths.from_storage_root(storage_root)
    sha = "a" * 40

    class Client:
        def dataset_info(self, repo_id: str) -> SimpleNamespace:
            return SimpleNamespace(sha=sha)

        def list_repo_files(self, repo_id: str, *, repo_type: str, revision: str) -> list[str]:
            return []

        def model_info(
            self, repo_id: str, *, revision: str | None = None, files_metadata: bool = False
        ) -> SimpleNamespace:
            return _fake_model_info(revision or sha, siblings=(("model.safetensors", 1024),))

        def auth_check(self, *, repo_id: str, repo_type: str) -> object:
            return None

    recorded_cache_dirs: list[object] = []

    def fake_snapshot(
        repo: str,
        *,
        revision: str | None = None,
        token: object = None,
        allow_patterns: object = None,
        cache_dir: object = None,
    ) -> str:
        recorded_cache_dirs.append(cache_dir)
        out = Path(cache_paths.hf_hub_cache) / "models--org--m" / "snapshots" / (revision or sha)
        out.mkdir(parents=True, exist_ok=True)
        return str(out)

    monkeypatch.setattr(bl_hf_mod, "snapshot_download", fake_snapshot)
    for key in ("HF_HOME", "HF_HUB_CACHE", "HF_XET_CACHE", "TMPDIR", "UV_CACHE_DIR"):
        monkeypatch.delenv(key, raising=False)

    source = ModuleHF(
        None,
        Client(),
        cache_paths=cache_paths,
        disk_margin_gb=5.0,
        disk_free_bytes=lambda _p: 50 * _GIB,
    )
    resolved = source.resolve("org/m", sha)
    base, adapter = source.download(resolved)
    assert adapter is None
    assert recorded_cache_dirs == [cache_paths.hf_hub_cache]
    assert base.parent.parent.parent == Path(cache_paths.hf_hub_cache)

    child_env = serving_process_env({"sampler_backend": "pytorch"}, {}, cache_paths.env_vars())
    for env_key, expected in cache_paths.env_vars().items():
        assert child_env[env_key] == expected
    assert child_env["VLLM_USE_FLASHINFER_SAMPLER"] == "0"

    # End-to-end build_module_runner wires ManagedVllm env_overrides from spec.storage_root.
    class FakeGpuMon:
        def snapshot(self, watch_pids: tuple[int, ...] = ()) -> GpuSnapshot:
            return GpuSnapshot("Fake", 49140.0, 42000.0, ())

    deps, _, _ = services(tmp_path)
    raw_cfg = yaml.safe_load(Path("configs/m1/smoke.yaml").read_text(encoding="utf-8"))
    raw_cfg["storage_root"] = str(storage_root)
    spec = ModuleRunSpec.model_validate(raw_cfg)
    monkeypatch.setattr("gx.composition.default_model_source", lambda **_kw: source)
    runner = build_module_runner(spec, services=deps, gpu_monitor=FakeGpuMon())
    assert isinstance(runner.server, ManagedVllm)
    try:
        assert runner.server.env_overrides == cache_paths.env_vars()
    finally:
        runner.server.close()

    # Run real bash flow on unit_run.sh with mocked .venv/bin/gx-ops, uv, docker, ninja
    # when running in POSIX bash environment (always exercised on Linux CI).
    bash = shutil.which("bash")
    if bash is not None and os.name != "nt":
        sandbox = tmp_path / "unit_sandbox"
        (sandbox / ".venv/bin").mkdir(parents=True)
        (sandbox / "serving").mkdir()
        (sandbox / "serving/uv.lock").write_text("lock\n", encoding="utf-8")
        (sandbox / "bootstrap/judge").mkdir(parents=True)
        (sandbox / "scripts").mkdir()
        shutil.copy2("scripts/unit_run.sh", sandbox / "scripts/unit_run.sh")
        marker = sandbox / "prepared.txt"
        cfg_file = sandbox / "nested.yaml"
        cfg_file.write_text(
            Path("configs/m2_pilot/smoke_qwen3_coder_30b.yaml").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        fake_ops = sandbox / ".venv/bin/gx-ops"
        fake_ops.write_text(
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    'if [[ "$1" == "config-kind" ]]; then echo "module"; exit 0; fi',
                    'if [[ "$1" == "serving-env" ]]; then',
                    '  echo "kind_name=module"',
                    '  echo "requires_serving=true"',
                    f'  echo "storage_root={storage_root}"',
                    f'  echo "hf_home={cache_paths.hf_home}"',
                    f'  echo "hf_hub_cache={cache_paths.hf_hub_cache}"',
                    f'  echo "hf_xet_cache={cache_paths.hf_xet_cache}"',
                    f'  echo "tmpdir={cache_paths.tmpdir}"',
                    f'  echo "uv_cache_dir={cache_paths.uv_cache_dir}"',
                    "  exit 0",
                    "fi",
                    "exit 0",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        fake_ops.chmod(0o755)
        fake_run = sandbox / ".venv/bin/gx-run"
        fake_run.write_text(
            f'#!/usr/bin/env bash\necho "gx-run:$HF_HOME:$HF_HUB_CACHE:$HF_XET_CACHE:$TMPDIR:$UV_CACHE_DIR" >> "{marker}"\n',
            encoding="utf-8",
        )
        fake_run.chmod(0o755)
        fake_py = sandbox / ".venv/bin/python"
        fake_py.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        fake_py.chmod(0o755)
        fake_uv = sandbox / "bin/uv"
        fake_uv.parent.mkdir(parents=True)
        fake_uv.write_text(
            f'#!/usr/bin/env bash\nmkdir -p "$UV_PROJECT_ENVIRONMENT/bin"\ntouch "$UV_PROJECT_ENVIRONMENT/bin/ninja"\nchmod +x "$UV_PROJECT_ENVIRONMENT/bin/ninja"\necho "uv:$HF_HOME:$HF_HUB_CACHE:$HF_XET_CACHE:$TMPDIR:$UV_CACHE_DIR" >> "{marker}"\n',
            encoding="utf-8",
        )
        fake_uv.chmod(0o755)
        fake_docker = sandbox / "bin/docker"
        fake_docker.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        fake_docker.chmod(0o755)
        fake_home = sandbox / "home"
        (fake_home / ".local/bin").mkdir(parents=True)
        shutil.copy2(fake_uv, fake_home / ".local/bin/uv")
        run_env = {
            "PATH": f"{fake_home / '.local/bin'}:{sandbox / 'bin'}:{os.environ.get('PATH', '')}",
            "HOME": str(fake_home),
        }
        proc = subprocess.run(
            [bash, str(sandbox / "scripts/unit_run.sh"), str(cfg_file), "a" * 32],
            cwd=sandbox,
            env=run_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert marker.is_file()
        marker_text = marker.read_text(encoding="utf-8")
        expected_tail = f"{cache_paths.hf_home}:{cache_paths.hf_hub_cache}:{cache_paths.hf_xet_cache}:{cache_paths.tmpdir}:{cache_paths.uv_cache_dir}"
        assert f"uv:{expected_tail}" in marker_text
        assert f"gx-run:{expected_tail}" in marker_text


def test_s2_host_disk_margin_required_and_pre_download_check_uses_uncached_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reg = load_host_registry("configs/hosts.yaml")
    assert reg.get("a6000").disk_margin_gb == 20.0
    assert reg.get("local").disk_margin_gb == 5.0
    with pytest.raises(ValidationError):
        HostSpec(name="bad")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        HostSpec(name="bad", disk_margin_gb=0)

    sha = "b" * 40
    storage_root = tmp_path / "storage"
    cache_paths = StorageCachePaths.from_storage_root(storage_root)

    class Client:
        def dataset_info(self, repo_id: str) -> SimpleNamespace:
            return SimpleNamespace(sha=sha)

        def list_repo_files(self, repo_id: str, *, repo_type: str, revision: str) -> list[str]:
            return []

        def model_info(
            self, repo_id: str, *, revision: str | None = None, files_metadata: bool = False
        ) -> SimpleNamespace:
            return _fake_model_info(
                sha,
                siblings=(
                    ("model-00001.safetensors", 10 * _GIB),
                    ("model-00002.safetensors", 6 * _GIB),
                    ("README.md", 50 * _GIB),  # excluded by allow_patterns
                ),
            )

        def auth_check(self, *, repo_id: str, repo_type: str) -> object:
            return None

    download_calls: list[str] = []

    def fake_snapshot(repo: str, **_kwargs: object) -> str:
        download_calls.append(repo)
        out = Path(cache_paths.hf_hub_cache) / "models--org--big" / "snapshots" / sha
        out.mkdir(parents=True, exist_ok=True)
        return str(out)

    monkeypatch.setattr(bl_hf_mod, "snapshot_download", fake_snapshot)
    source = ModuleHF(
        None,
        Client(),
        cache_paths=cache_paths,
        disk_margin_gb=20.0,
        disk_free_bytes=lambda _p: 30 * _GIB,
    )
    resolved = source.resolve("org/big", sha)
    # Needs 16 GiB weights + 20 GiB margin = 36 GiB > 30 GiB available -> fails before download!
    with pytest.raises(RuntimeError) as exc:
        source.download(resolved)
    msg = str(exc.value)
    assert cache_paths.hf_hub_cache in msg
    assert "36.00 GiB" in msg
    assert "30.00 GiB" in msg
    assert download_calls == []

    # Cache model-00001.safetensors (10 GiB): remaining = 6 GiB + 20 GiB margin = 26 GiB <= 30 GiB!
    snap_file = (
        Path(cache_paths.hf_hub_cache)
        / "models--org--big"
        / "snapshots"
        / sha
        / "model-00001.safetensors"
    )
    snap_file.parent.mkdir(parents=True, exist_ok=True)
    snap_file.write_bytes(b"cached")
    base, _ = source.download(resolved)
    assert download_calls == ["org/big"]
    assert base.name == sha


def test_s3_hf_sha_mismatch_pool_tags_models_lock_and_leaderboard_filter(
    tmp_path: Path,
) -> None:
    pinned_sha = "c" * 40
    wrong_sha = "d" * 40

    class MismatchClient:
        def dataset_info(self, repo_id: str) -> SimpleNamespace:
            return SimpleNamespace(sha=pinned_sha)

        def list_repo_files(self, repo_id: str, *, repo_type: str, revision: str) -> list[str]:
            return []

        def model_info(
            self, repo_id: str, *, revision: str | None = None, files_metadata: bool = False
        ) -> SimpleNamespace:
            return _fake_model_info(wrong_sha)

        def auth_check(self, *, repo_id: str, repo_type: str) -> object:
            return None

    with pytest.raises(RuntimeError, match="Pinned revision mismatch"):
        ModuleHF(
            None,
            MismatchClient(),
            cache_paths=StorageCachePaths.from_storage_root(tmp_path / "hf"),
            disk_margin_gb=5.0,
            disk_free_bytes=lambda _p: 50 * _GIB,
        ).resolve("org/m", pinned_sha)

    # Check pool of 1 model vs pool of >1 models.
    deps, store, _ = services(tmp_path)
    models_reg = load_model_registry("configs/models.yaml")

    class DummyPoolExecutor:
        def load_units(self, spec: ModuleRunSpec, directory: Path) -> Sequence[Json]:
            return [{"id": "u1"}]

        def run_unit(self, unit: Json, spec: ModuleRunSpec, directory: Path) -> Json:
            return {"id": "u1", "ok": True}

        def compute_metrics(
            self,
            rows: Sequence[Json],
            spec: ModuleRunSpec,
            directory: Path,
            tracker: Tracking,
            gpu_snapshot: GpuSnapshot | None = None,
        ) -> Metrics:
            return {"pass_at_1": 1.0}

    def _exec_factory(_s: ModuleRunSpec, _d: Services) -> DummyPoolExecutor:
        return DummyPoolExecutor()

    def _pool_exec_factory(
        _s: ModuleRunSpec, _d: Services, _p: ServingProvider | None = None
    ) -> DummyPoolExecutor:
        return DummyPoolExecutor()

    class DummyProvider:
        @property
        def active_model_id(self) -> str | None:
            return None

        @property
        def start_gpu_snapshots(self) -> dict[str, GpuSnapshot]:
            return {}

        def acquire(self, model_id: str) -> ServingInference:
            raise AssertionError("not used")

        def stop_active(self) -> None:
            return None

        def resume_active(self) -> None:
            return None

        def close(self) -> None:
            return None

    mod_reg = ModuleRegistry()
    register_m2_pilot(mod_reg)
    mod_reg.register_spec(
        ModuleSpec(
            name="m2_test_pool",
            owner="test",
            benchmarks=("eval-hint-v1",),
            metrics=("pass_at_1",),
            primary_metric="pass_at_1",
            executor_factory=_exec_factory,
            requires_model=False,
            uses_model_pool=True,
            pool_executor_factory=_pool_exec_factory,
        )
    )

    smoke_spec = ModuleRunSpec.model_validate(
        yaml.safe_load(Path("configs/m2_pilot/smoke_qwen3_coder_30b.yaml").read_text(encoding="utf-8"))
    ).model_copy(update={"module": "m2_test_pool", "run_kind": "baseline", "publish_catalog": False})
    single_dir, _, single_run_id = ModuleRunner(
        deps, mod_reg, models=models_reg, serving_provider=DummyProvider()
    ).run(smoke_spec)
    single_rec = store.get(single_run_id)
    coder_entry = models_reg.get("Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8")
    assert single_rec.tags["revision"] == coder_entry.revision
    assert single_rec.tags["revision_kind"] == "model_sha"
    assert "model_revisions" not in single_rec.tags
    assert (single_dir / "models_lock.json").is_file()
    assert (single_dir / "models_lock.json") in store.artifacts

    pilot_spec = ModuleRunSpec.model_validate(
        yaml.safe_load(Path("configs/m2_pilot/pilot.yaml").read_text(encoding="utf-8"))
    ).model_copy(update={"module": "m2_test_pool", "run_kind": "baseline", "publish_catalog": False})
    multi_dir, _, multi_run_id = ModuleRunner(
        deps, mod_reg, models=models_reg, serving_provider=DummyProvider()
    ).run(pilot_spec)
    multi_rec = store.get(multi_run_id)
    expected_pairs = [
        f"{m.model_id}@{models_reg.get(m.model_id).revision}" for m in pilot_spec.models
    ]
    expected_digest = hashlib.sha1(";".join(expected_pairs).encode("utf-8")).hexdigest()
    assert multi_rec.tags["revision"] == expected_digest
    assert multi_rec.tags["revision_kind"] == "pool_digest"
    assert multi_rec.tags["model_revisions"] == ",".join(expected_pairs)
    lock_payload = json.loads((multi_dir / "models_lock.json").read_text(encoding="utf-8"))
    assert lock_payload["revision_kind"] == "pool_digest"
    assert len(lock_payload["models"]) == len(pilot_spec.models)
    assert set(lock_payload["models"][0].keys()) == {
        "model_id",
        "revision",
        "dtype",
        "quantization",
        "serving_mode",
    }
    assert (multi_dir / "models_lock.json") in store.artifacts

    # Leaderboard includes only revision_kind=model_sha (excludes pool_digest & untagged runs).
    groups = build_leaderboard(store, module="m2_test_pool")
    assert len(groups) == 1
    assert [e.run_id for e in groups[0].entries] == [single_run_id]

    untagged = store.create("m2_test_pool", {"run_kind": "baseline", "module": "m2_test_pool"})
    store.metrics(untagged.run_id, {"pass_at_1": 0.99})
    meta_file = tmp_path / "untagged_meta.json"
    meta_file.write_text(
        json.dumps(
            {
                "config": {
                    "module": "m2_test_pool",
                    "run_kind": "baseline",
                    "dataset_repo": "guidelet/eval-hint-v1",
                    "dataset_revision": "7c93f211f800fd2e977dc5d9465a1660099a8ddd",
                }
            }
        ),
        encoding="utf-8",
    )
    store.artifact(untagged.run_id, meta_file)
    store.terminate(untagged.run_id, failed=False)
    groups_after = build_leaderboard(store, module="m2_test_pool")
    assert [e.run_id for e in groups_after[0].entries] == [single_run_id]


def test_i1_baseline_queue_enforces_disk_space_and_requires_cache_args(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage_root = tmp_path / "fast-disk"
    cache_paths = StorageCachePaths.from_storage_root(storage_root)
    with pytest.raises(TypeError):
        BaselineHF(None)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="positive and finite"):
        BaselineHF(
            None,
            cache_paths=cache_paths,
            disk_margin_gb=0.0,
            disk_free_bytes=lambda _p: 50 * _GIB,
        )

    sha = "e" * 40

    class QueueClient:
        def dataset_info(self, repo_id: str) -> SimpleNamespace:
            return SimpleNamespace(sha=sha)

        def list_repo_files(self, repo_id: str, *, repo_type: str, revision: str) -> list[str]:
            return []

        def model_info(
            self, repo_id: str, *, revision: str | None = None, files_metadata: bool = False
        ) -> SimpleNamespace:
            return _fake_model_info(sha, siblings=(("model.safetensors", 10 * _GIB),))

        def auth_check(self, *, repo_id: str, repo_type: str) -> object:
            return None

    import gx.adapters.baseline as bl_adapter_mod
    import gx.composition as comp_mod

    class FakeJudge:
        image_id = "sha256:fake"

        def __init__(self, _cfg: object = None) -> None:
            return None

    class FakeDetector:
        pass

    deps, _, _ = services(tmp_path)
    monkeypatch.setattr(comp_mod, "default_services", lambda: deps)
    monkeypatch.setattr(comp_mod, "hf_token", lambda: None)
    monkeypatch.setattr(comp_mod, "default_store", lambda: deps.store)
    monkeypatch.setattr(comp_mod, "default_gpu_monitor", lambda commands=None: SimpleNamespace())
    monkeypatch.setattr(bl_adapter_mod, "DockerJudge", FakeJudge)
    monkeypatch.setattr(bl_adapter_mod, "LinguaDetector", FakeDetector)
    qs = default_baseline_queue_services(storage_root=str(storage_root), host="a6000")
    assert isinstance(qs.source, BaselineHF)
    assert qs.source.cache_paths == cache_paths
    assert qs.source.disk_margin_gb == 20.0
    assert qs.source._disk_free_bytes is disk_free_bytes

    snapshot_calls: list[str] = []

    def _record_snapshot(repo: str, **_kw: object) -> str:
        snapshot_calls.append(repo)
        return ""

    monkeypatch.setattr(bl_hf_mod, "snapshot_download", _record_snapshot)
    monkeypatch.setattr(qs.source, "client", QueueClient())
    monkeypatch.setattr(qs.source, "_disk_free_bytes", lambda _p: 25 * _GIB)
    folder = tmp_path / "queue_run"
    folder.mkdir()
    entry = QueueEntry(module="codegen", repo="org/q-model", size="7B", vram_budget_gb=17.0)
    with pytest.raises(RuntimeError, match="Model preparation blocked") as queue_exc:
        _prepare_model_weights(
            entry,
            folder,
            {"priority": 1, "module": "codegen", "model": "org/q-model", "size": "7B"},
            {"results": []},
            qs.source,
            {},
            {},
            lambda: None,
        )
    assert isinstance(queue_exc.value.__cause__, RuntimeError)
    assert "Insufficient disk space" in str(queue_exc.value.__cause__)
    assert snapshot_calls == []


def test_i2_adapter_does_not_mutate_environ_and_passes_explicit_cache_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage_root = tmp_path / "fast-disk"
    cache_paths = StorageCachePaths.from_storage_root(storage_root)
    sha = "b" * 40
    for key in ("HF_HOME", "HF_HUB_CACHE", "HF_XET_CACHE", "TMPDIR", "UV_CACHE_DIR"):
        monkeypatch.delenv(key, raising=False)

    class Client:
        def dataset_info(self, repo_id: str) -> SimpleNamespace:
            return SimpleNamespace(sha=sha)

        def list_repo_files(self, repo_id: str, *, repo_type: str, revision: str) -> list[str]:
            return []

        def model_info(
            self, repo_id: str, *, revision: str | None = None, files_metadata: bool = False
        ) -> SimpleNamespace:
            return _fake_model_info(
                sha,
                siblings=(("LICENSE", 16), ("model.safetensors", 1024)),
            )

        def auth_check(self, *, repo_id: str, repo_type: str) -> object:
            return None

    license_file = tmp_path / "LICENSE"
    license_file.write_text("apache-2.0", encoding="utf-8")
    seen_hub_cache_dirs: list[object] = []
    seen_snapshot_cache_dirs: list[object] = []

    def fake_hub_dl(
        repo: str, filename: str, *, revision: str | None = None, token: object = None, cache_dir: object = None
    ) -> str:
        _ = (repo, filename, revision, token)
        seen_hub_cache_dirs.append(cache_dir)
        return str(license_file)

    def fake_snapshot_dl(
        repo: str,
        *,
        revision: str | None = None,
        token: object = None,
        allow_patterns: object = None,
        cache_dir: object = None,
    ) -> str:
        _ = (repo, token, allow_patterns)
        seen_snapshot_cache_dirs.append(cache_dir)
        out = Path(cache_paths.hf_hub_cache) / "models--org--m" / "snapshots" / str(revision or sha)
        out.mkdir(parents=True, exist_ok=True)
        return str(out)

    monkeypatch.setattr(bl_hf_mod, "hf_hub_download", fake_hub_dl)
    monkeypatch.setattr(bl_hf_mod, "snapshot_download", fake_snapshot_dl)

    source = BaselineHF(
        None,
        Client(),
        cache_paths=cache_paths,
        disk_margin_gb=5.0,
        disk_free_bytes=lambda _p: 50 * _GIB,
    )
    resolved = source.resolve("org/m", sha)
    source.download(resolved)
    assert seen_hub_cache_dirs == [cache_paths.hf_hub_cache]
    assert seen_snapshot_cache_dirs == [cache_paths.hf_hub_cache]
    for key in ("HF_HOME", "HF_HUB_CACHE", "HF_XET_CACHE", "TMPDIR", "UV_CACHE_DIR"):
        assert key not in os.environ

    # Composition root configures env (needed for hf_xet) once before constructing adapter.
    comp_source = default_model_source(storage_root=str(storage_root), disk_margin_gb=5.0)
    assert isinstance(comp_source, ModuleHF)
    for key, expected in cache_paths.env_vars().items():
        assert os.environ[key] == expected


def test_i3_missing_sibling_size_raises_clear_error(tmp_path: Path) -> None:
    storage_root = tmp_path / "fast-disk"
    cache_paths = StorageCachePaths.from_storage_root(storage_root)
    sha = "f" * 40

    class UnknownSizeClient:
        def dataset_info(self, repo_id: str) -> SimpleNamespace:
            return SimpleNamespace(sha=sha)

        def list_repo_files(self, repo_id: str, *, repo_type: str, revision: str) -> list[str]:
            return []

        def model_info(
            self, repo_id: str, *, revision: str | None = None, files_metadata: bool = False
        ) -> SimpleNamespace:
            return _fake_model_info(
                sha,
                siblings=(
                    ("config.json", 512),
                    ("model-00001.safetensors", None),
                ),
            )

        def auth_check(self, *, repo_id: str, repo_type: str) -> object:
            return None

    source = ModuleHF(
        None,
        UnknownSizeClient(),
        cache_paths=cache_paths,
        disk_margin_gb=5.0,
        disk_free_bytes=lambda _p: 500 * _GIB,
    )
    resolved = source.resolve("org/unknown-size", sha)
    with pytest.raises(RuntimeError) as exc:
        source.download(resolved)
    msg = str(exc.value)
    assert "model-00001.safetensors" in msg
    assert sha in msg
    assert "không biết kích thước file" in msg
