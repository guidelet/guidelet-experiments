"""Tests for Part A fixes: F1 (pinned ModelSource.resolve), N1 (GPU snapshot), N2 (HostSpec timezone)."""

import ast
import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import gx.adapters.baseline_hf as bl_hf_mod
from gx.adapters.baseline_hf import BaselineHF, ModuleHF
from gx.adapters.baseline_serving import ManagedVllm
from gx.adapters.storage import create_directory as storage_create_directory
from gx.baseline.queue import QueueEntry, _prepare_model_weights
from gx.baseline.types import BaselineSettings, Completion, Generation
from gx.composition import build_module_runner, default_model_source
from gx.config import Dataset, ExperimentConfig, Model
from gx.framework import ModuleRegistry, ModuleRunner, default_metric_registry, load_model_registry
from gx.framework.runner import load_module_run_spec
from gx.hosts import HostSpec
from gx.modules.m1 import M1ModuleExecutor
from gx.modules.m1 import register as register_m1
from gx.modules.m1.metrics import compute_codegen_metrics, register_m1_metrics
from gx.ports import GpuSnapshot, Json
from gx.run import SmokeRun
from gx.run import create_directory as run_create_directory
from gx.serving_env import StorageCachePaths
from tests.fakes import FakeClock, FakeModelSource, services
from tests.test_kc5_framework import FakeM1Inference, FakeM1Judge, make_fake_problems

PINNED_SHA = "1" * 40
LATEST_SHA = "2" * 40
BASE_LATEST_SHA = "3" * 40


def _fake_model_info(
    sha: str,
    *,
    license_name: str,
    siblings: tuple[str, ...],
) -> SimpleNamespace:
    return SimpleNamespace(
        sha=sha,
        gated=False,
        siblings=[SimpleNamespace(rfilename=name) for name in siblings],
        card_data={"license": license_name},
    )


def test_f1_baseline_hf_resolve_reads_model_info_license_and_adapter_at_pinned_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_info_calls: list[tuple[str, str | None]] = []
    download_calls: list[tuple[str, str, str | None]] = []

    pinned_license = tmp_path / "license_pinned.txt"
    pinned_license.write_text("pinned-apache-text", encoding="utf-8")
    latest_license = tmp_path / "license_latest.txt"
    latest_license.write_text("latest-mit-text", encoding="utf-8")

    pinned_adapter = tmp_path / "adapter_pinned.json"
    pinned_adapter.write_text(
        json.dumps({"base_model_name_or_path": "org/base", "r": 16}), encoding="utf-8"
    )
    latest_adapter = tmp_path / "adapter_latest.json"
    latest_adapter.write_text(
        json.dumps({"base_model_name_or_path": "org/other-base", "r": 64}), encoding="utf-8"
    )

    class FakeClient:
        def dataset_info(self, repo_id: str) -> SimpleNamespace:
            return SimpleNamespace(sha=LATEST_SHA)

        def list_repo_files(self, repo_id: str, *, repo_type: str, revision: str) -> list[str]:
            return []

        def model_info(
            self, repo_id: str, *, revision: str | None = None, files_metadata: bool = False
        ) -> SimpleNamespace:
            model_info_calls.append((repo_id, revision))
            if repo_id == "org/adapter":
                if revision == PINNED_SHA:
                    return _fake_model_info(
                        PINNED_SHA,
                        license_name="apache-2.0",
                        siblings=("LICENSE", "adapter_config.json"),
                    )
                return _fake_model_info(
                    LATEST_SHA,
                    license_name="mit",
                    siblings=("LICENSE", "adapter_config.json"),
                )
            return _fake_model_info(
                BASE_LATEST_SHA,
                license_name="llama3",
                siblings=(),
            )

        def auth_check(self, *, repo_id: str, repo_type: str) -> object:
            return None

    def fake_hf_hub_download(
        repo: str,
        filename: str,
        *,
        revision: str | None = None,
        token: object = None,
        cache_dir: object = None,
    ) -> str:
        _ = cache_dir
        download_calls.append((repo, filename, revision))
        if filename == "LICENSE":
            return str(pinned_license if revision == PINNED_SHA else latest_license)
        if filename == "adapter_config.json":
            return str(pinned_adapter if revision == PINNED_SHA else latest_adapter)
        raise AssertionError(f"Unexpected file request: {filename}")

    monkeypatch.setattr(bl_hf_mod, "hf_hub_download", fake_hf_hub_download)
    source = BaselineHF(
        None,
        FakeClient(),
        cache_paths=StorageCachePaths.from_storage_root(tmp_path / "cache"),
        disk_margin_gb=5.0,
        disk_free_bytes=lambda _p: 50 * 1024**3,
    )
    resolved = source.resolve("org/adapter", PINNED_SHA)

    assert resolved["revision"] == PINNED_SHA
    assert resolved["license_record"]["revision"] == PINNED_SHA
    assert resolved["license_record"]["license"] == "apache-2.0"
    assert resolved["license_record"]["license_text"] == "pinned-apache-text"
    assert resolved["lora_rank"] == 16
    assert resolved["base_repo"] == "org/base"
    assert resolved["base_revision"] == BASE_LATEST_SHA
    assert ("org/adapter", PINNED_SHA) in model_info_calls
    assert ("org/adapter", "LICENSE", PINNED_SHA) in download_calls
    assert ("org/adapter", "adapter_config.json", PINNED_SHA) in download_calls

    with pytest.raises(ValueError, match="Pinned revision is required"):
        source.resolve("org/adapter", "")


def test_f1_module_hf_rejects_adapter_without_calling_latest_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    latest_called: list[str] = []

    class AdapterClient:
        def dataset_info(self, repo_id: str) -> SimpleNamespace:
            return SimpleNamespace(sha=LATEST_SHA)

        def list_repo_files(self, repo_id: str, *, repo_type: str, revision: str) -> list[str]:
            return []

        def model_info(
            self, repo_id: str, *, revision: str | None = None, files_metadata: bool = False
        ) -> SimpleNamespace:
            if revision is None:
                latest_called.append(repo_id)
            return _fake_model_info(
                PINNED_SHA,
                license_name="apache-2.0",
                siblings=("adapter_config.json",),
            )

        def auth_check(self, *, repo_id: str, repo_type: str) -> object:
            return None

    def fail_download(*_args: object, **_kwargs: object) -> str:
        raise AssertionError("Should reject adapter before downloading adapter_config.json base")

    monkeypatch.setattr(bl_hf_mod, "hf_hub_download", fail_download)
    assert isinstance(
        default_model_source(storage_root=str(tmp_path / "cache"), disk_margin_gb=5.0),
        ModuleHF,
    )

    module_source = ModuleHF(
        None,
        AdapterClient(),
        cache_paths=StorageCachePaths.from_storage_root(tmp_path / "cache"),
        disk_margin_gb=5.0,
        disk_free_bytes=lambda _p: 50 * 1024**3,
    )
    with pytest.raises(ValueError, match="adapter model chưa hỗ trợ"):
        module_source.resolve("org/adapter", PINNED_SHA)
    assert latest_called == []


def test_f1_build_module_runner_rejects_adapter_model_from_source(tmp_path: Path) -> None:
    deps, _, _ = services(tmp_path)
    spec = load_module_run_spec("configs/m1/smoke.yaml")
    adapter_source = FakeModelSource(
        base_path=tmp_path / "base",
        models={
            spec.model_id: {
                "repo": spec.model_id,
                "revision": "c03e6d358207e414f1eca0bb1891e29f1db0e242",
                "base_repo": "org/unpinned-base",
                "base_revision": LATEST_SHA,
                "license_record": {"license": "apache-2.0"},
            }
        },
    )
    with pytest.raises(ValueError, match="adapter model chưa hỗ trợ"):
        build_module_runner(spec, services=deps, model_source=adapter_source)


def test_n1_compute_codegen_metrics_has_no_hidden_gpu_defaults() -> None:
    reg = default_metric_registry()
    register_m1_metrics(reg)
    rows: list[Json] = [
        {
            "id": "p1",
            "rating_group": "low",
            "verdict": "AC",
            "tokens": 10,
            "seconds": 0.5,
            "peak_vram_mib": 1000.0,
        }
    ]
    with pytest.raises(TypeError):
        compute_codegen_metrics(rows, reg)  # type: ignore[call-arg]
    res = compute_codegen_metrics(rows, reg, gpu_shared=False, gpu_free_at_start_mib=42123.5)
    assert res["gpu_shared"] == 0.0
    assert res["gpu_free_at_start_mib"] == 42123.5


def test_n1_managed_vllm_before_load_and_module_runner_propagate_free_vram_mib(
    tmp_path: Path,
) -> None:
    class FakeGpuMonitor:
        def __init__(self, free_mib: float) -> None:
            self.free_mib = free_mib
            self.calls: list[tuple[int, ...]] = []

        def snapshot(self, watch_pids: tuple[int, ...] = ()) -> GpuSnapshot:
            self.calls.append(watch_pids)
            return GpuSnapshot("NVIDIA RTX A6000", 49140.0, self.free_mib, ())

    monitor = FakeGpuMonitor(free_mib=42315.5)
    serving_dir = tmp_path / "serving"
    serving_dir.mkdir()
    managed = ManagedVllm(
        resolved={"repo": "org/m", "revision": PINNED_SHA, "license_record": {"license": "mit"}},
        base=tmp_path,
        adapter=None,
        folder=serving_dir,
        serving={
            "gpu_memory_utilization": 0.35,
            "max_num_seqs": 1,
            "max_model_len": 4096,
            "sampler_backend": "pytorch",
        },
        quantization="none",
        before_load=lambda: monitor.snapshot(()),
    )
    assert managed.start_gpu_snapshot is None
    managed._record_before_load()
    assert monitor.calls == [()]
    assert managed.start_gpu_snapshot is not None
    assert managed.start_gpu_snapshot.free_mib == 42315.5

    class SnapshotFakeServer:
        def __init__(self) -> None:
            self._snap: GpuSnapshot | None = None

        @property
        def start_gpu_snapshot(self) -> GpuSnapshot | None:
            return self._snap

        def start(self) -> None:
            self._snap = monitor.snapshot(())

        def stop(self) -> None:
            return None

        def close(self) -> None:
            return None

        def generate(self, prompt: str, settings: Generation) -> Completion:
            return FakeM1Inference().generate(prompt, settings)

    deps, _store, hub = services(tmp_path)
    snapshot_dir = tmp_path / "m1_ds"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    problems = make_fake_problems(40)
    (snapshot_dir / "problems.json").write_text(
        json.dumps([p.model_dump() for p in problems]), encoding="utf-8"
    )
    hub.snapshot_path = snapshot_dir
    spec = load_module_run_spec("configs/m1/smoke.yaml").model_copy(
        update={"dataset_path": str(snapshot_dir), "max_problems": 1}
    )
    metric_reg = default_metric_registry()
    register_m1_metrics(metric_reg)
    mod_reg = ModuleRegistry()
    srv = SnapshotFakeServer()
    register_m1(
        mod_reg,
        executor_factory=lambda _s, svc, server=None: M1ModuleExecutor(
            svc, server or FakeM1Inference(), FakeM1Judge(), metric_registry=metric_reg
        ),
    )
    runner = ModuleRunner(deps, mod_reg, models=load_model_registry("configs/models.yaml"), server=srv)
    _dir, metrics, _run_id = runner.run(spec)
    assert metrics["gpu_free_at_start_mib"] == 42315.5
    assert metrics["gpu_shared"] == 1.0


def test_n2_run_directory_uses_host_timezone_via_clock_across_runners_and_storage(
    tmp_path: Path,
) -> None:
    utc_instant = datetime(2026, 11, 12, 19, 15, 0, tzinfo=UTC)
    clock = FakeClock(utc_instant)
    deps, _store, hub = services(tmp_path)
    deps = replace(deps, clock=clock)

    snapshot_dir = tmp_path / "m1_ds"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    problems = make_fake_problems(40)
    (snapshot_dir / "problems.json").write_text(
        json.dumps([p.model_dump() for p in problems]), encoding="utf-8"
    )
    hub.snapshot_path = snapshot_dir

    spec = load_module_run_spec("configs/m1/smoke.yaml").model_copy(
        update={"dataset_path": str(snapshot_dir), "max_problems": 1}
    )
    metric_reg = default_metric_registry()
    register_m1_metrics(metric_reg)
    mod_reg = ModuleRegistry()
    register_m1(
        mod_reg,
        executor_factory=lambda _s, svc, _srv=None: M1ModuleExecutor(
            svc, FakeM1Inference(), FakeM1Judge(), metric_registry=metric_reg
        ),
    )

    class StaticMonitor:
        def snapshot(self, watch_pids: tuple[int, ...] = ()) -> GpuSnapshot:
            return GpuSnapshot("Fake", 49140.0, 42000.0, ())

    hcm_host = HostSpec(name="a6000", timezone="Asia/Ho_Chi_Minh", disk_margin_gb=20)
    la_host = HostSpec(name="west", timezone="America/Los_Angeles", disk_margin_gb=5)
    dir_hcm, _, _ = ModuleRunner(
        deps,
        mod_reg,
        models=load_model_registry("configs/models.yaml"),
        gpu_monitor=StaticMonitor(),
        host=hcm_host,
    ).run(spec)
    dir_la, _, _ = ModuleRunner(
        deps,
        mod_reg,
        models=load_model_registry("configs/models.yaml"),
        gpu_monitor=StaticMonitor(),
        host=la_host,
    ).run(spec)
    assert dir_hcm.name.startswith("20261113_")
    assert dir_la.name.startswith("20261112_")

    exp_cfg = ExperimentConfig(
        module="codegen",
        name="n2-check",
        kind="baseline",
        dataset=Dataset(source="hf", repo="org/ds", revision=PINNED_SHA),
        model=Model(repo="org/m", revision=PINNED_SHA),
        baseline=BaselineSettings(
            generation=Generation(temperature=0.0, top_p=1.0, max_tokens=16),
            size="7B",
        ),
    )
    assert run_create_directory(
        deps.runs, exp_cfg, deps.storage, clock, suffix="abc12345", host=hcm_host
    ).name.startswith("20261113_")
    assert run_create_directory(
        deps.runs, exp_cfg, deps.storage, clock, suffix="def67890", host=la_host
    ).name.startswith("20261112_")
    assert storage_create_directory(tmp_path / "s1", exp_cfg, clock, hcm_host).name.startswith(
        "20261113_"
    )
    assert storage_create_directory(tmp_path / "s2", exp_cfg, clock, la_host).name.startswith(
        "20261112_"
    )

    smoke_cfg = ExperimentConfig(
        module="codegen",
        name="n2-smoke",
        kind="smoke",
        dataset=Dataset(source="synthetic"),
    )
    cfg_path = tmp_path / "exp.yaml"
    cfg_path.write_text(yaml.safe_dump(smoke_cfg.model_dump(mode="json")), encoding="utf-8")
    vn_dir, _ = SmokeRun(deps, host=hcm_host).run(cfg_path, allow_dirty=True)
    la_dir, _ = SmokeRun(deps, host=la_host).run(cfg_path, allow_dirty=True)
    assert vn_dir.name.startswith("20261113_")
    assert la_dir.name.startswith("20261112_")


def test_n2_no_direct_datetime_now_outside_clock_adapter() -> None:
    violations: list[str] = []
    for path in sorted(Path("src/gx").rglob("*.py")):
        if path == Path("src/gx/adapters/clock.py"):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "now"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "datetime"
            ):
                violations.append(f"{path}:{node.lineno}")
    assert violations == []


def test_f1_baseline_queue_model_lock_json_unchanged_for_full_and_adapter_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter_cfg = tmp_path / "adapter_config.json"
    adapter_cfg.write_text(
        json.dumps({"base_model_name_or_path": "org/base", "r": 32}), encoding="utf-8"
    )

    class QueueClient:
        def dataset_info(self, repo_id: str) -> SimpleNamespace:
            return SimpleNamespace(sha=LATEST_SHA)

        def list_repo_files(self, repo_id: str, *, repo_type: str, revision: str) -> list[str]:
            return []

        def model_info(
            self, repo_id: str, *, revision: str | None = None, files_metadata: bool = False
        ) -> SimpleNamespace:
            if repo_id == "org/full":
                return _fake_model_info(LATEST_SHA, license_name="apache-2.0", siblings=())
            if repo_id == "org/adapter":
                return _fake_model_info(
                    PINNED_SHA, license_name="mit", siblings=("adapter_config.json",)
                )
            return _fake_model_info(BASE_LATEST_SHA, license_name="llama3", siblings=())

        def auth_check(self, *, repo_id: str, repo_type: str) -> object:
            return None

    monkeypatch.setattr(bl_hf_mod, "hf_hub_download", lambda *_a, **_k: str(adapter_cfg))
    source = BaselineHF(
        None,
        QueueClient(),
        cache_paths=StorageCachePaths.from_storage_root(tmp_path / "cache"),
        disk_margin_gb=5.0,
        disk_free_bytes=lambda _p: 50 * 1024**3,
    )
    monkeypatch.setattr(source, "download", lambda resolved: (tmp_path / "base", None))

    for repo, expected in [
        (
            "org/full",
            {
                "repo": "org/full",
                "revision": LATEST_SHA,
                "license_record": {
                    "repo": "org/full",
                    "revision": LATEST_SHA,
                    "gated": "False",
                    "license": "apache-2.0",
                    "card_url": f"https://huggingface.co/org/full/blob/{LATEST_SHA}/README.md",
                },
                "weight_format": "full/merged model (no adapter_config.json)",
            },
        ),
        (
            "org/adapter",
            {
                "repo": "org/adapter",
                "revision": PINNED_SHA,
                "license_record": {
                    "repo": "org/adapter",
                    "revision": PINNED_SHA,
                    "gated": "False",
                    "license": "mit",
                    "card_url": f"https://huggingface.co/org/adapter/blob/{PINNED_SHA}/README.md",
                },
                "base_repo": "org/base",
                "base_revision": BASE_LATEST_SHA,
                "base_license": {
                    "repo": "org/base",
                    "revision": BASE_LATEST_SHA,
                    "gated": "False",
                    "license": "llama3",
                    "card_url": f"https://huggingface.co/org/base/blob/{BASE_LATEST_SHA}/README.md",
                },
                "lora_rank": 32,
            },
        ),
    ]:
        folder = tmp_path / repo.replace("/", "_")
        folder.mkdir()
        entry = QueueEntry(
            module="codegen",
            repo=repo,
            size="7B",
            vram_budget_gb=17.0,
        )
        _prepare_model_weights(
            entry,
            folder,
            {"priority": 1, "module": "codegen", "model": repo, "size": "7B"},
            {"results": []},
            source,
            {},
            {},
            lambda: None,
        )
        lock_payload = json.loads((folder / "model-lock.json").read_text("utf-8"))
        assert lock_payload == expected


def test_gated_403_raises_license_blocked_without_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from huggingface_hub.errors import GatedRepoError

    from gx.adapters.baseline import VllmInference
    from gx.baseline.types import LicenseBlocked

    class GatedClient:
        def dataset_info(self, repo_id: str) -> SimpleNamespace:
            return SimpleNamespace(sha=LATEST_SHA)

        def list_repo_files(self, repo_id: str, *, repo_type: str, revision: str) -> list[str]:
            return []

        def model_info(
            self, repo_id: str, *, revision: str | None = None, files_metadata: bool = False
        ) -> SimpleNamespace:
            resp = SimpleNamespace(status_code=403, headers={}, request=SimpleNamespace(url="https://huggingface.co"))
            raise GatedRepoError("403 gated", response=resp)

        def auth_check(self, *, repo_id: str, repo_type: str) -> object:
            raise AssertionError("auth_check not needed")

    source = BaselineHF(
        None,
        GatedClient(),
        cache_paths=StorageCachePaths.from_storage_root(tmp_path / "cache"),
        disk_margin_gb=5.0,
        disk_free_bytes=lambda _p: 50 * 1024**3,
    )
    with pytest.raises(LicenseBlocked, match="Access denied"):
        source.resolve("meta-llama/Llama-3.1-8B-Instruct", PINNED_SHA)

    def gated_download(*_args: object, **_kwargs: object) -> str:
        resp = SimpleNamespace(status_code=403, headers={}, request=SimpleNamespace(url="https://huggingface.co"))
        raise GatedRepoError("403 download denied", response=resp)

    monkeypatch.setattr(bl_hf_mod, "snapshot_download", gated_download)
    with pytest.raises(LicenseBlocked, match="Access denied"):
        source.download({"repo": "meta-llama/Llama-3.1-8B-Instruct", "revision": PINNED_SHA})

    import io
    import urllib.request
    from typing import Self

    recorded_payload: dict[str, object] = {}

    class FakeHttpResponse(io.BytesIO):
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    def fake_urlopen(req: urllib.request.Request, timeout: int = 0) -> FakeHttpResponse:
        _ = timeout
        assert isinstance(req.data, bytes)
        recorded_payload.update(json.loads(req.data.decode("utf-8")))
        body = json.dumps(
            {
                "choices": [
                    {
                        "message": {"content": "fixed", "reasoning": None},
                        "finish_reason": "length",
                    }
                ],
                "usage": {"completion_tokens": 42},
            }
        ).encode("utf-8")
        return FakeHttpResponse(body)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    inf = VllmInference("org/m")
    gen = Generation(
        temperature=0.7,
        top_p=0.8,
        top_k=20,
        repetition_penalty=1.0,
        max_tokens=1024,
        seed=42,
        chat_template_kwargs={"enable_thinking": False},
        messages=[{"role": "user", "content": "merged prompt"}],
    )
    comp = inf.generate("ignored", gen)
    assert comp.finish_reason == "length"
    assert comp.tokens == 42
    assert recorded_payload["messages"] == [{"role": "user", "content": "merged prompt"}]
    assert recorded_payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert recorded_payload["top_k"] == 20
    assert recorded_payload["repetition_penalty"] == 1.0


