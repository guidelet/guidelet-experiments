"""Comprehensive tests for KC-5: module runner, model/metric registries, sweep, leaderboard, M1 smoke, and M3 boundary."""

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
import yaml
from pydantic import ValidationError

from gx.baseline.metrics import compute_hint_metrics, register_baseline_metrics
from gx.baseline.scoring import wilson
from gx.baseline.types import Completion, Generation, Judgment, Language, Problem
from gx.baseline.types import TestCase as ProblemTestCase
from gx.blackout import BlackoutGuard, JsonStateStore
from gx.composition import build_composite_store, load_module_registry
from gx.config import TrackingConfig
from gx.framework import (
    BOOTSTRAP_RESAMPLES,
    ModuleRegistry,
    ModuleRunner,
    ModuleRunSpec,
    SweepConfig,
    build_leaderboard,
    default_metric_registry,
    expand_sweep,
    export_leaderboard,
    load_metric_specs,
    load_model_registry,
    paired_bootstrap_ci,
    run_sweep,
    safe_filename_component,
    validate_required_tags,
)
from gx.framework.runner import load_module_run_spec
from gx.gpu import GpuBudget
from gx.hosts import BlackoutPolicy, load_host_registry
from gx.modules.m1 import M1ModuleExecutor
from gx.modules.m1 import register as register_m1
from gx.modules.m1.metrics import compute_codegen_metrics, register_m1_metrics
from gx.modules.m3 import register as register_m3
from gx.ports import GpuSnapshot, Json, Metrics
from tests.fakes import FakeClock, FakeHub, FakeSleeper, FakeStore, services


class FakeM1GpuMonitor:
    def snapshot(self, watch_pids: tuple[int, ...] = ()) -> GpuSnapshot:
        return GpuSnapshot("Fake RTX A6000", 49140.0, 42000.0, ())

HCM = ZoneInfo("Asia/Ho_Chi_Minh")


class FakeM1Inference:
    def __init__(self, valid_json: bool = True) -> None:
        self.valid_json = valid_json
        self.prompts: list[str] = []

    def generate(self, prompt_text: str, settings: Generation) -> Completion:
        self.prompts.append(prompt_text)
        if not self.valid_json:
            return Completion(text="invalid output", tokens=10, seconds=0.5, peak_vram_mib=1024.0)
        payload = json.dumps(
            {
                "approach": "direct sum",
                "idea": "read a and b",
                "complexity": "O(1)",
                "concepts": ["io"],
                "code": "#include <iostream>\nint main(){int a,b;std::cin>>a>>b;std::cout<<a+b;}",
            }
        )
        return Completion(text=payload, tokens=42, seconds=1.25, peak_vram_mib=2048.0)


class FakeM1Judge:
    @property
    def image_id(self) -> str:
        return "sha256:fakejudge"

    def evaluate(self, problem: Problem, code: str, language: Language) -> Judgment:
        return Judgment(verdict="AC")


def make_fake_problems(count: int = 40) -> list[Problem]:
    return [
        Problem(
            id="1263/C" if idx == 1 else f"p{idx:02d}",
            contest_id="contest-smoke",
            contest_start=0,
            rating=800 if idx % 3 == 0 else (1600 if idx % 3 == 1 else 2100),
            statement=f"Problem {idx} statement",
            time_limit=1.0,
            memory_limit=256,
            tests=[ProblemTestCase(input="2 3\n", output="5\n")],
            source_split="test",
        )
        for idx in range(1, count + 1)
    ]


def _legacy_codegen_metrics(
    rows: list[Json], gpu_shared: bool = True, gpu_free_at_start_mib: float = 0.0
) -> Metrics:
    eligible = [row for row in rows if row["verdict"] != "JUDGE_UNSUPPORTED"]
    if not eligible:
        raise RuntimeError("No judge-supported M1 samples")
    metrics: Metrics = {
        "n": float(len(eligible)),
        "gpu_shared": float(gpu_shared),
        "gpu_free_at_start_mib": gpu_free_at_start_mib,
        "requested_n": float(len(rows)),
        "judge_unsupported_count": float(len(rows) - len(eligible)),
        "peak_vram_mib": max(float(r["peak_vram_mib"]) for r in rows),
    }
    for verdict in ["AC", "WA", "CE", "TLE", "RE", "PARSE_ERROR"]:
        count = sum(r["verdict"] == verdict for r in eligible)
        metrics[f"{verdict.lower()}_count"] = float(count)
        metrics[f"{verdict.lower()}_rate"] = count / len(eligible)
    metrics["pass_at_1"] = metrics["ac_rate"]
    lo, hi = wilson(int(metrics["ac_count"]), len(eligible))
    metrics.update(wilson_low=lo, wilson_high=hi)
    for group in ["low", "mid", "high"]:
        selected = [r for r in eligible if r["rating_group"] == group]
        metrics[f"{group}_n"] = float(len(selected))
        metrics[f"{group}_ac"] = float(sum(r["verdict"] == "AC" for r in selected))
    metrics["mean_output_tokens"] = sum(int(r["tokens"]) for r in rows) / len(rows)
    metrics["mean_seconds"] = sum(float(r["seconds"]) for r in rows) / len(rows)
    return metrics


def test_registries_duplicate_unknown_and_models_yaml_validation(tmp_path: Path) -> None:
    mod_reg = ModuleRegistry()
    register_m3(mod_reg)
    assert mod_reg.names() == ["m3"]
    with pytest.raises(ValueError, match="Duplicate module: m3"):
        register_m3(mod_reg)
    with pytest.raises(ValueError, match="Unknown module: unknown"):
        mod_reg.get("unknown")

    # configs/models.yaml contains registered models
    configs_models = load_model_registry("configs/models.yaml")
    assert "Qwen/Qwen2.5-Coder-7B-Instruct" in configs_models.names()
    qwen = configs_models.get("Qwen/Qwen2.5-Coder-7B-Instruct")
    assert qwen.revision == "c03e6d358207e414f1eca0bb1891e29f1db0e242"
    assert qwen.serving_mode == "vllm"
    assert qwen.quantization == "none"
    assert qwen.dtype == "bfloat16"

    # Temporary models YAML in tmp_path
    models_yaml = tmp_path / "models.yaml"
    models_yaml.write_text(
        yaml.safe_dump(
            {
                "models": [
                    {
                        "model_id": "test-org/model-a",
                        "revision": "a" * 40,
                        "serving_mode": "vllm",
                        "quantization": "fp8",
                        "dtype": "bfloat16",
                        "license_gate": False,
                    },
                    {
                        "model_id": "test-org/model-b",
                        "revision": "b" * 40,
                        "serving_mode": "vllm",
                        "quantization": "bitsandbytes",
                        "dtype": "float16",
                        "license_gate": False,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    repo_models = load_model_registry(models_yaml)
    assert set(repo_models.names()) == {"test-org/model-a", "test-org/model-b"}
    cf_entry = repo_models.get("test-org/model-a")
    assert cf_entry.revision == "a" * 40
    assert cf_entry.quantization == "fp8"
    assert cf_entry.dtype == "bfloat16"

    with pytest.raises(ValueError, match="Duplicate model_id"):
        repo_models.register_model(cf_entry)
    with pytest.raises(ValueError, match="Unknown model_id"):
        repo_models.get("nonexistent/model")

    bad_rev_yaml = tmp_path / "bad_rev.yaml"
    bad_rev_yaml.write_text(
        yaml.safe_dump(
            {
                "models": [
                    {
                        "model_id": "org/m",
                        "revision": "not-a-40-hex-sha",
                        "serving_mode": "vllm",
                        "quantization": "none",
                        "dtype": "bfloat16",
                        "license_gate": False,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="40-character"):
        load_model_registry(bad_rev_yaml)

    missing_quant_yaml = tmp_path / "missing_quant.yaml"
    missing_quant_yaml.write_text(
        yaml.safe_dump(
            {
                "models": [
                    {
                        "model_id": "org/m",
                        "revision": "a" * 40,
                        "serving_mode": "vllm",
                        "dtype": "bfloat16",
                        "license_gate": False,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_model_registry(missing_quant_yaml)

    missing_dtype_yaml = tmp_path / "missing_dtype.yaml"
    missing_dtype_yaml.write_text(
        yaml.safe_dump(
            {
                "models": [
                    {
                        "model_id": "org/m",
                        "revision": "a" * 40,
                        "serving_mode": "vllm",
                        "quantization": "none",
                        "license_gate": False,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_model_registry(missing_dtype_yaml)

    metric_reg = default_metric_registry()
    with pytest.raises(ValueError, match="Duplicate metric: mean_seconds"):
        metric_reg.register("mean_seconds", lambda _: metric_reg.create("mean_seconds"))
    with pytest.raises(ValueError, match="Unknown metric: bogus"):
        metric_reg.create("bogus")

    specs_yaml = tmp_path / "metrics.yaml"
    specs_yaml.write_text(
        yaml.safe_dump({"metrics": [{"name": "mean_output_tokens"}, {"name": "mean_seconds"}]}),
        encoding="utf-8",
    )
    loaded_specs = load_metric_specs(specs_yaml)
    assert [s.name for s in loaded_specs] == ["mean_output_tokens", "mean_seconds"]


def test_missing_required_run_tags_fails_before_execution(tmp_path: Path) -> None:
    base_tags: dict[str, str] = {
        "model_id": "test-org/model",
        "revision": "a" * 40,
        "serving_mode": "vllm",
        "prompt_version": "m1-v1",
        "module": "m1",
        "run_kind": "smoke",
    }
    assert validate_required_tags(base_tags).model_id == "test-org/model"

    for key in ("model_id", "revision", "serving_mode", "prompt_version", "module", "run_kind"):
        incomplete = dict(base_tags)
        incomplete[key] = ""
        with pytest.raises(ValueError, match="Missing required run tags"):
            validate_required_tags(incomplete)

    deps, store, _ = services(tmp_path)
    mod_reg = ModuleRegistry()
    executed = False

    metric_reg = default_metric_registry()
    register_m1_metrics(metric_reg)

    def _should_not_run(spec: ModuleRunSpec, svc: object) -> M1ModuleExecutor:
        nonlocal executed
        executed = True
        return M1ModuleExecutor(deps, FakeM1Inference(), FakeM1Judge(), metric_registry=metric_reg)

    register_m1(mod_reg, executor_factory=_should_not_run)
    runner = ModuleRunner(deps, mod_reg)
    spec_missing_rev = ModuleRunSpec(
        module="m1",
        name="missing-rev",
        run_kind="smoke",
        host="a6000",
        model_id="test-org/model",
        revision=None,
        serving_mode="vllm",
        prompt_version="m1-v1",
        benchmark="eval-codegen-v1",
    )
    with pytest.raises(ValueError, match="Missing required run tags"):
        runner.run(spec_missing_rev)
    assert not executed and store.list_runs() == []


def test_m1_and_m2_metric_strategies_match_legacy_numbers_exactly_and_classify_hf(
    tmp_path: Path,
) -> None:
    sample_rows: list[Json] = [
        {
            "id": "p1",
            "rating_group": "low",
            "verdict": "AC",
            "tokens": 120,
            "seconds": 1.5,
            "peak_vram_mib": 14200.0,
        },
        {
            "id": "p2",
            "rating_group": "low",
            "verdict": "WA",
            "tokens": 200,
            "seconds": 2.25,
            "peak_vram_mib": 14550.5,
        },
        {
            "id": "p3",
            "rating_group": "mid",
            "verdict": "CE",
            "tokens": 95,
            "seconds": 0.75,
            "peak_vram_mib": 14100.0,
        },
        {
            "id": "p4",
            "rating_group": "mid",
            "verdict": "TLE",
            "tokens": 310,
            "seconds": 3.5,
            "peak_vram_mib": 15120.25,
        },
        {
            "id": "p5",
            "rating_group": "high",
            "verdict": "RE",
            "tokens": 180,
            "seconds": 1.8,
            "peak_vram_mib": 14800.0,
        },
        {
            "id": "p6",
            "rating_group": "high",
            "verdict": "PARSE_ERROR",
            "tokens": 410,
            "seconds": 4.1,
            "peak_vram_mib": 14900.0,
        },
        {
            "id": "p7",
            "rating_group": "high",
            "verdict": "AC",
            "tokens": 150,
            "seconds": 1.6,
            "peak_vram_mib": 14750.0,
        },
        {
            "id": "p8",
            "rating_group": "mid",
            "verdict": "JUDGE_UNSUPPORTED",
            "tokens": 88,
            "seconds": 0.9,
            "peak_vram_mib": 15300.75,
        },
    ]
    expected = _legacy_codegen_metrics(sample_rows, gpu_shared=True, gpu_free_at_start_mib=24576.0)
    metric_reg = default_metric_registry()
    register_m1_metrics(metric_reg)
    actual = compute_codegen_metrics(sample_rows, metric_reg, gpu_shared=True, gpu_free_at_start_mib=24576.0)
    assert actual.keys() == expected.keys()
    for k, v in expected.items():
        assert actual[k] == v, f"Mismatch on {k}: {actual[k]} != {v}"

    hint_rows: list[Json] = [
        {
            "leaks_code": 0.0,
            "vietnamese": 1.0,
            "four_levels": 1.0,
            "length_chars": 450.0,
            "length_words": 90.0,
            "seconds": 1.2,
            "tokens": 110.0,
            "peak_vram_mib": 12000.0,
        },
        {
            "leaks_code": 1.0,
            "vietnamese": 1.0,
            "four_levels": 0.0,
            "length_chars": 600.0,
            "length_words": 120.0,
            "seconds": 1.8,
            "tokens": 140.0,
            "peak_vram_mib": 12500.0,
        },
    ]
    register_baseline_metrics(metric_reg)
    hint_metrics = compute_hint_metrics(hint_rows, metric_reg, gpu_shared=False, gpu_free_at_start_mib=40000.0)
    assert hint_metrics["leaks_code_rate"] == 0.5
    assert hint_metrics["vietnamese_rate"] == 1.0
    assert hint_metrics["mean_seconds"] == 1.5
    assert hint_metrics["mean_tokens"] == 125.0
    assert hint_metrics["peak_vram_mib"] == 12500.0

    # Verify HuggingFaceTrackingSink uses MetricRegistry kind lookup from composition
    primary, hub = FakeStore(), FakeHub()
    composite = build_composite_store(
        primary,
        tmp_path,
        hub,
        tracking_config=TrackingConfig(hf_sync=True, hf_sync_every=0),
    )
    run = composite.create("codegen", {})
    meta_file = tmp_path / "run_meta.json"
    meta_file.write_text(
        json.dumps({"config": {"module": "codegen", "name": "kind-split"}}), encoding="utf-8"
    )
    composite.artifact(run.run_id, meta_file)
    composite.metrics(run.run_id, actual)
    composite.terminate(run.run_id, failed=False)
    perf_json = json.loads(hub.files["metrics/performance.json"])
    qual_json = json.loads(hub.files["metrics/quality.json"])
    assert set(perf_json.keys()) == {"mean_output_tokens", "mean_seconds", "peak_vram_mib"}
    assert "pass_at_1" in qual_json and "wilson_low" in qual_json


def test_sweep_deterministic_ids_and_resume_skips_completed(tmp_path: Path) -> None:
    models_yaml = tmp_path / "models.yaml"
    models_yaml.write_text(
        yaml.safe_dump(
            {
                "models": [
                    {
                        "model_id": "test-org/model-1",
                        "revision": "a" * 40,
                        "serving_mode": "vllm",
                        "quantization": "fp8",
                        "dtype": "bfloat16",
                        "license_gate": False,
                    },
                    {
                        "model_id": "test-org/model-2",
                        "revision": "b" * 40,
                        "serving_mode": "vllm",
                        "quantization": "fp8",
                        "dtype": "bfloat16",
                        "license_gate": False,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    models = load_model_registry(models_yaml)
    cfg = SweepConfig(
        module="m1",
        name_prefix="m1-sweep",
        run_kind="exploratory",
        host="a6000",
        prompt_version="m1-v1",
        benchmark="eval-codegen-v1",
        dataset_repo="guidelet/eval-codegen-v1",
        dataset_revision="c68defd4142fc5461199e1179f2559b4ae47b1ec",
        max_problems=2,
        models=["test-org/model-1", "test-org/model-2"],
        grid={"temperature": [0.2, 0.6]},
        generation={"top_p": 0.95, "top_k": 20, "repetition_penalty": 1.1, "max_tokens": 512, "seed": 42},
        gpu=GpuBudget(vram_budget_gb=17.0),
        enabled_modules=["m1"],
    )
    first_expansion = expand_sweep(cfg, models)
    second_expansion = expand_sweep(cfg, models)
    assert len(first_expansion) == 4
    assert [e.sweep_run_id for e in first_expansion] == [e.sweep_run_id for e in second_expansion]
    assert len({e.sweep_run_id for e in first_expansion}) == 4

    deps, _store, hub = services(tmp_path)
    snapshot_dir = tmp_path / "sweep_dataset_snapshot"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    fake_problems = make_fake_problems(40)
    (snapshot_dir / "problems.json").write_text(
        json.dumps([p.model_dump() for p in fake_problems]), encoding="utf-8"
    )
    hub.snapshot_path = snapshot_dir

    metric_reg = default_metric_registry()
    register_m1_metrics(metric_reg)

    call_count = 0

    def _counting_factory(spec: ModuleRunSpec, svc: object) -> M1ModuleExecutor:
        nonlocal call_count
        call_count += 1
        return M1ModuleExecutor(deps, FakeM1Inference(), FakeM1Judge(), metric_registry=metric_reg)

    mod_reg = ModuleRegistry()
    register_m1(mod_reg, executor_factory=_counting_factory)
    runner = ModuleRunner(deps, mod_reg, models=models, gpu_monitor=FakeM1GpuMonitor())
    state_file = tmp_path / "sweep_state.json"

    res1 = run_sweep(cfg, models, runner, state_store=JsonStateStore(state_file), sweep_dir=tmp_path / "sw")
    assert len(res1) == 4 and call_count == 4
    assert all(not r.skipped_resume for r in res1)

    res2 = run_sweep(cfg, models, runner, state_store=JsonStateStore(state_file), sweep_dir=tmp_path / "sw")
    assert len(res2) == 4 and call_count == 4
    assert all(r.skipped_resume for r in res2)
    assert [r.run_id for r in res2] == [r.run_id for r in res1]


def test_sweep_config_requires_non_empty_host() -> None:
    with pytest.raises(ValueError, match="host"):
        SweepConfig(
            module="m1",
            name_prefix="m1-sweep",
            run_kind="exploratory",
            prompt_version="m1-v1",
            benchmark="eval-codegen-v1",
            models=["test/model"],
        )  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="host must not be empty or whitespace"):
        SweepConfig(
            module="m1",
            name_prefix="m1-sweep",
            run_kind="exploratory",
            host="   ",
            prompt_version="m1-v1",
            benchmark="eval-codegen-v1",
            models=["test/model"],
        )


def test_leaderboard_filtering_paired_bootstrap_and_dataset_separation(tmp_path: Path) -> None:
    ref_vec = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0] * 4
    cand_better = [1.0 if i % 2 == 0 else v for i, v in enumerate(ref_vec)]
    res_better_1 = paired_bootstrap_ci(cand_better, ref_vec, resamples=BOOTSTRAP_RESAMPLES, seed=42)
    res_better_2 = paired_bootstrap_ci(cand_better, ref_vec, resamples=BOOTSTRAP_RESAMPLES, seed=42)
    assert res_better_1 == res_better_2
    assert res_better_1.resamples == 10_000
    assert res_better_1.ci_low > 0.0 and res_better_1.significantly_better is True
    assert res_better_1.verdict == "tốt hơn rõ rệt"

    cand_tied = list(ref_vec)
    cand_tied[0] = 1.0
    cand_tied[1] = 0.0
    res_tied = paired_bootstrap_ci(cand_tied, ref_vec, resamples=BOOTSTRAP_RESAMPLES, seed=42)
    assert res_tied.ci_low <= 0.0 <= res_tied.ci_high
    assert res_tied.significantly_better is False
    assert res_tied.verdict == "không khác biệt rõ rệt"

    store = FakeStore()
    rev_a = "a" * 40
    rev_b = "b" * 40
    gen_common: dict[str, object] = {
        "temperature": 0.0,
        "top_p": 0.95,
        "max_tokens": 512,
        "seed": 42,
    }

    def _seed_run(
        rid: str,
        kind: str,
        model_id: str,
        ds_rev: str,
        gen_cfg: dict[str, object],
        scores: list[float],
        pass_at_1: float,
        latency: float,
    ) -> str:
        rec = store.create("m1", {})
        store.tag(rec.run_id, "run_kind", kind)
        store.tag(rec.run_id, "module", "m1")
        store.tag(rec.run_id, "model_id", model_id)
        store.tag(rec.run_id, "revision", "1" * 40)
        store.tag(rec.run_id, "revision_kind", "model_sha")
        store.metrics(rec.run_id, {"pass_at_1": pass_at_1, "mean_seconds": latency})
        meta: Json = {
            "config": {
                "module": "m1",
                "run_kind": kind,
                "model_id": model_id,
                "revision": "1" * 40,
                "dataset_repo": "guidelet/eval-codegen-v1",
                "dataset_revision": ds_rev,
                "generation": gen_cfg,
            },
            "per_problem_scores": {f"p{i:02d}": s for i, s in enumerate(scores)},
        }
        meta_dir = tmp_path / rid
        meta_dir.mkdir(parents=True, exist_ok=True)
        meta_p = meta_dir / "run_meta.json"
        meta_p.write_text(json.dumps(meta), encoding="utf-8")
        store.artifact(rec.run_id, meta_p)
        store.terminate(rec.run_id, failed=False)
        return rec.run_id

    _seed_run("run_base", "baseline", "model-base", rev_a, gen_common, ref_vec, 0.5, 2.0)
    _seed_run("run_better", "finetune", "model-better", rev_a, gen_common, cand_better, 0.75, 1.8)
    _seed_run("run_smoke", "smoke", "model-smoke", rev_a, gen_common, cand_better, 0.9, 1.0)
    _seed_run("run_exp", "exploratory", "model-exp", rev_a, gen_common, cand_better, 0.85, 1.2)
    other_ds_id = _seed_run(
        "run_other_ds", "baseline", "model-ds-b", rev_b, gen_common, ref_vec, 0.5, 2.0
    )

    groups = build_leaderboard(store, module="m1")
    assert len(groups) == 2

    grp_a = next(g for g in groups if g.dataset_revision == rev_a)
    grp_b = next(g for g in groups if g.dataset_revision == rev_b)

    assert [e.model_id for e in grp_a.entries] == ["model-better", "model-base"]
    assert grp_a.entries[0].comparison is not None
    assert grp_a.entries[0].comparison.verdict == "tốt hơn rõ rệt"
    assert grp_a.entries[1].comparison is None
    assert [e.run_id for e in grp_b.entries] == [other_ds_id]

    md_out, json_out = export_leaderboard(
        groups,
        markdown_path=tmp_path / "lb.md",
        json_path=tmp_path / "lb.json",
    )
    assert "tốt hơn rõ rệt" in md_out.read_text(encoding="utf-8")
    assert "model-smoke" not in md_out.read_text(encoding="utf-8")
    assert "model-exp" not in md_out.read_text(encoding="utf-8")
    parsed_json = json.loads(json_out.read_text(encoding="utf-8"))
    assert len(parsed_json["groups"]) == 2


def test_m1_smoke_end_to_end_and_m3_stops_at_missing_adapter(tmp_path: Path) -> None:
    deps, store, hub = services(tmp_path)
    snapshot_dir = tmp_path / "smoke_dataset_snapshot"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    fake_problems = make_fake_problems(40)
    (snapshot_dir / "problems.json").write_text(
        json.dumps([p.model_dump() for p in fake_problems]), encoding="utf-8"
    )
    hub.snapshot_path = snapshot_dir

    models_yaml = tmp_path / "smoke_models.yaml"
    models_yaml.write_text(
        yaml.safe_dump(
            {
                "models": [
                    {
                        "model_id": "test-model-smoke",
                        "revision": "c" * 40,
                        "serving_mode": "vllm",
                        "quantization": "fp8",
                        "dtype": "bfloat16",
                        "license_gate": False,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    models = load_model_registry(models_yaml)

    smoke_spec = ModuleRunSpec(
        module="m1",
        name="m1-smoke",
        run_kind="smoke",
        host="a6000",
        gpu=GpuBudget(vram_budget_gb=17.0),
        model_id="test-model-smoke",
        prompt_version="m1-v1",
        benchmark="eval-codegen-v1",
        dataset_repo="guidelet/eval-codegen-v1",
        dataset_revision="c68defd4142fc5461199e1179f2559b4ae47b1ec",
        seed=42,
        max_problems=3,
        checkpoint_every=1,
        generation={
            "temperature": 0.2,
            "top_p": 0.95,
            "top_k": 20,
            "repetition_penalty": 1.1,
            "max_tokens": 512,
            "seed": 42,
        },
        metrics=["codegen_quality", "mean_output_tokens", "mean_seconds", "peak_vram_mib"],
        enabled_modules=["m1", "m3"],
        publish_catalog=True,
    )
    model_entry = models.get(smoke_spec.model_id)

    metric_reg = default_metric_registry()
    register_m1_metrics(metric_reg)

    mod_reg = ModuleRegistry()
    register_m1(
        mod_reg,
        executor_factory=lambda _spec, svc: M1ModuleExecutor(
            svc, FakeM1Inference(), FakeM1Judge(), metric_registry=metric_reg
        ),
    )
    register_m3(mod_reg)

    host_reg = load_host_registry()
    clock = FakeClock(datetime(2026, 11, 11, 5, 40, 0, tzinfo=HCM))
    sleeper = FakeSleeper(clock)
    guard = BlackoutGuard(host_reg.get("a6000"), BlackoutPolicy(host_reg), clock, sleeper)

    runner = ModuleRunner(
        deps, mod_reg, models=models, guard=guard, gpu_monitor=FakeM1GpuMonitor()
    )
    run_dir, metrics, run_id = runner.run(
        smoke_spec,
        resolved_revision=model_entry.revision,
        resolved_serving_mode=model_entry.serving_mode,
    )
    assert (run_dir / "finished.json").is_file()
    assert metrics["pass_at_1"] == 1.0
    assert metrics["n"] == 3.0
    assert metrics["mean_output_tokens"] == 42.0
    assert len(sleeper.calls) >= 1

    rec = store.get(run_id)
    for key in ("model_id", "revision", "serving_mode", "prompt_version", "module", "run_kind"):
        assert key in rec.tags and key in rec.params
    assert rec.tags["run_kind"] == "smoke"
    assert run_id in hub.records

    lb_groups = build_leaderboard(store, module="m1", hub=hub)
    assert lb_groups == []

    comp_reg = load_module_registry(["m3"])
    m3_runner = ModuleRunner(deps, comp_reg, models=models)
    m3_spec = ModuleRunSpec(
        module="m3",
        name="m3-check",
        run_kind="smoke",
        host="a6000",
        model_id=model_entry.model_id,
        revision=model_entry.revision,
        serving_mode=model_entry.serving_mode,
        prompt_version="m3-v0",
        benchmark="m3-placeholder",
        publish_catalog=False,
    )
    with pytest.raises(RuntimeError, match="adapter M3 chưa có"):
        m3_runner.run(m3_spec)


def test_m1_load_units_missing_problems_json_raises_not_fallback(tmp_path: Path) -> None:
    deps, _, hub = services(tmp_path)
    empty_snapshot = tmp_path / "empty_snapshot"
    empty_snapshot.mkdir(parents=True, exist_ok=True)
    hub.snapshot_path = empty_snapshot

    metric_reg = default_metric_registry()
    register_m1_metrics(metric_reg)
    executor = M1ModuleExecutor(deps, FakeM1Inference(), FakeM1Judge(), metric_registry=metric_reg)
    spec = ModuleRunSpec(
        module="m1",
        name="test-missing-json",
        run_kind="smoke",
        host="a6000",
        model_id="test-m",
        revision="a" * 40,
        serving_mode="vllm",
        prompt_version="m1-v1",
        benchmark="eval-codegen-v1",
        dataset_repo="guidelet/eval-codegen-v1",
        dataset_revision="c68defd4142fc5461199e1179f2559b4ae47b1ec",
        generation={"temperature": 0.2, "top_p": 0.95, "max_tokens": 512, "seed": 42},
    )
    with pytest.raises(FileNotFoundError, match="Missing problems.json in dataset snapshot"):
        executor.load_units(spec, tmp_path)


def test_m1_missing_or_undecided_generation_raises(tmp_path: Path) -> None:
    deps, _, _ = services(tmp_path)
    metric_reg = default_metric_registry()
    register_m1_metrics(metric_reg)
    executor = M1ModuleExecutor(deps, FakeM1Inference(), FakeM1Judge(), metric_registry=metric_reg)
    problem = make_fake_problems(1)[0]

    spec_missing_gen = ModuleRunSpec(
        module="m1",
        name="gen-test-1",
        run_kind="smoke",
        host="a6000",
        model_id="test-m",
        revision="a" * 40,
        serving_mode="vllm",
        prompt_version="m1-v1",
        benchmark="eval-codegen-v1",
        generation={},
    )
    with pytest.raises(ValueError, match="Missing or undecided generation parameter"):
        executor.run_unit(problem.model_dump(), spec_missing_gen, tmp_path)

    spec_none_val = ModuleRunSpec(
        module="m1",
        name="gen-test-2",
        run_kind="smoke",
        host="a6000",
        model_id="test-m",
        revision="a" * 40,
        serving_mode="vllm",
        prompt_version="m1-v1",
        benchmark="eval-codegen-v1",
        generation={"temperature": None, "top_p": 0.95, "max_tokens": 512, "seed": 42},
    )
    with pytest.raises(ValueError, match="Missing or undecided generation parameter 'temperature'"):
        executor.run_unit(problem.model_dump(), spec_none_val, tmp_path)

    spec_placeholder = ModuleRunSpec(
        module="m1",
        name="gen-test-3",
        run_kind="smoke",
        host="a6000",
        model_id="test-m",
        revision="a" * 40,
        serving_mode="vllm",
        prompt_version="m1-v1",
        benchmark="eval-codegen-v1",
        generation={"temperature": "<chưa chốt>", "top_p": 0.95, "max_tokens": 512, "seed": 42},
    )
    with pytest.raises(ValueError, match="Missing or undecided generation parameter 'temperature'"):
        executor.run_unit(problem.model_dump(), spec_placeholder, tmp_path)


def test_models_yaml_missing_quantization_raises(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "no_quant.yaml"
    bad_yaml.write_text(
        yaml.safe_dump(
            {
                "models": [
                    {
                        "model_id": "test/model",
                        "revision": "a" * 40,
                        "serving_mode": "vllm",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="quantization"):
        load_model_registry(bad_yaml)


def test_smoke_with_unregistered_model_raises_clear_error(tmp_path: Path) -> None:
    deps, _, _ = services(tmp_path)
    models = load_model_registry("configs/models.yaml")
    smoke_spec = load_module_run_spec("configs/m1/smoke.yaml")
    mod_reg = ModuleRegistry()
    metric_reg = default_metric_registry()
    register_m1_metrics(metric_reg)
    register_m1(
        mod_reg,
        executor_factory=lambda _spec, svc: M1ModuleExecutor(
            svc, FakeM1Inference(), FakeM1Judge(), metric_registry=metric_reg
        ),
    )
    runner = ModuleRunner(deps, mod_reg, models=models, gpu_monitor=FakeM1GpuMonitor())
    unregistered_spec = smoke_spec.model_copy(update={"model_id": "unregistered/model"})
    with pytest.raises(ValueError, match="chưa đăng ký trong models.yaml"):
        runner.run(unregistered_spec)


def test_framework_does_not_import_modules_or_baseline() -> None:
    framework_dir = Path("src/gx/framework")
    for py_file in sorted(framework_dir.rglob("*.py")):
        content = py_file.read_text(encoding="utf-8")
        assert "gx.modules" not in content, f"{py_file} must not import gx.modules"
        assert "gx.baseline" not in content, f"{py_file} must not import gx.baseline"


def test_safe_filename_component_sanitizes_and_prevents_collisions() -> None:
    import re

    safe_1263 = safe_filename_component("1263/C")
    assert re.fullmatch(r"1263_C-[0-9a-f]{8}", safe_1263)

    slash_id = safe_filename_component("a/b")
    underscore_id = safe_filename_component("a_b")
    assert slash_id.startswith("a_b-") and underscore_id.startswith("a_b-")
    assert slash_id != underscore_id

    tricky = [
        ".",
        "..",
        "/",
        "../etc/passwd",
        "a\\b",
        "a:b*c?d<e>f|g",
    ]
    outputs = [safe_filename_component(raw) for raw in tricky]
    assert len(set(outputs)) == len(tricky)
    for out in outputs:
        assert "/" not in out and "\\" not in out and ".." not in out and ":" not in out

    long_a = "x" * 120 + "_a"
    long_b = "x" * 120 + "_b"
    assert len(safe_filename_component(long_a)) <= 109
    assert safe_filename_component(long_a) != safe_filename_component(long_b)

    for empty in ("", "   "):
        with pytest.raises(ValueError, match="must not be empty"):
            safe_filename_component(empty)


def test_m1_preserves_original_ids_and_separates_colliding_artifacts(tmp_path: Path) -> None:
    deps, _store, hub = services(tmp_path)
    snapshot_dir = tmp_path / "collision_dataset_snapshot"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    ids = ["1263/C", "a/b", "a_b"]
    problems = make_fake_problems(40)
    for idx, pid in enumerate(ids):
        problems[idx] = problems[idx].model_copy(update={"id": pid})
    (snapshot_dir / "problems.json").write_text(
        json.dumps([p.model_dump() for p in problems]), encoding="utf-8"
    )
    hub.snapshot_path = snapshot_dir

    models = load_model_registry("configs/models.yaml")
    model_entry = models.get(models.names()[0])
    spec = ModuleRunSpec(
        module="m1",
        name="m1-collision-check",
        run_kind="smoke",
        host="a6000",
        gpu=GpuBudget(vram_budget_gb=17.0),
        model_id=model_entry.model_id,
        revision=model_entry.revision,
        serving_mode=model_entry.serving_mode,
        prompt_version="m1-v1",
        benchmark="eval-codegen-v1",
        dataset_path=str(snapshot_dir),
        max_problems=3,
        generation={"temperature": 0.2, "top_p": 0.95, "top_k": 20, "repetition_penalty": 1.1, "max_tokens": 512, "seed": 42},
        metrics=["codegen_quality"],
        publish_catalog=False,
    )
    metric_reg = default_metric_registry()
    register_m1_metrics(metric_reg)
    mod_reg = ModuleRegistry()
    register_m1(
        mod_reg,
        executor_factory=lambda _spec, svc: M1ModuleExecutor(
            svc, FakeM1Inference(), FakeM1Judge(), metric_registry=metric_reg
        ),
    )

    run_dir, metrics, _run_id = ModuleRunner(
        deps, mod_reg, models=models, gpu_monitor=FakeM1GpuMonitor()
    ).run(spec)
    assert metrics["n"] == 3.0

    artifact_dir = run_dir / "artifact"
    written_files = sorted(p.name for p in artifact_dir.iterdir() if p.is_file())
    expected_files = sorted(f"response-{safe_filename_component(pid)}.json" for pid in ids)
    assert written_files == expected_files
    assert not any(p.is_dir() for p in artifact_dir.iterdir())

    rows_data = json.loads((run_dir / "rows.json").read_text(encoding="utf-8"))
    assert [row["id"] for row in rows_data["rows"]] == ids
    for pid in ids:
        row_json = json.loads(
            (artifact_dir / f"response-{safe_filename_component(pid)}.json").read_text(encoding="utf-8")
        )
        assert row_json["id"] == pid

    resume_state = json.loads((run_dir / "resume_state.json").read_text(encoding="utf-8"))
    assert [entry["unit_id"] for entry in resume_state["results"]] == ids

