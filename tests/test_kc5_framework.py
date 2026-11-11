"""Comprehensive tests for KC-5: module runner, model/metric registries, sweep, leaderboard, M1 smoke, and M3 boundary."""

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
import yaml
from pydantic import ValidationError

from gx.baseline.scoring import wilson
from gx.baseline.types import Completion, Generation, Judgment, Language, Problem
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
    compute_codegen_metrics,
    compute_hint_metrics,
    default_metric_registry,
    expand_sweep,
    export_leaderboard,
    load_metric_specs,
    load_model_registry,
    paired_bootstrap_ci,
    run_sweep,
    validate_required_tags,
)
from gx.framework.runner import load_module_run_spec
from gx.hosts import BlackoutPolicy, load_host_registry
from gx.modules.m1 import M1ModuleExecutor
from gx.modules.m1 import register as register_m1
from gx.modules.m3 import register as register_m3
from gx.ports import Json, Metrics
from tests.fakes import FakeClock, FakeHub, FakeSleeper, FakeStore, services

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

    repo_models = load_model_registry("configs/models.yaml")
    assert set(repo_models.names()) == {"open-r1/codeforces", "open-r1/codeforces-submissions"}
    cf_entry = repo_models.get("open-r1/codeforces")
    assert cf_entry.revision == "fbe3f6e903ee854eec2e69e9d96d0306cde59baf"
    assert cf_entry.quantization == "none"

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
                        "license_gate": False,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_model_registry(missing_quant_yaml)

    metric_reg = default_metric_registry()
    with pytest.raises(ValueError, match="Duplicate metric: pass_at_1"):
        metric_reg.register("pass_at_1", lambda _: metric_reg.create("pass_at_1"))
    with pytest.raises(ValueError, match="Unknown metric: bogus"):
        metric_reg.create("bogus")

    specs_yaml = tmp_path / "metrics.yaml"
    specs_yaml.write_text(
        yaml.safe_dump({"metrics": [{"name": "pass_at_1"}, {"name": "mean_seconds"}]}),
        encoding="utf-8",
    )
    loaded_specs = load_metric_specs(specs_yaml)
    assert [s.name for s in loaded_specs] == ["pass_at_1", "mean_seconds"]


def test_missing_required_run_tags_fails_before_execution(tmp_path: Path) -> None:
    base_tags: dict[str, str] = {
        "model_id": "open-r1/codeforces",
        "revision": "a" * 40,
        "serving_mode": "vllm",
        "prompt_version": "m1-v1",
        "module": "m1",
        "run_kind": "smoke",
    }
    assert validate_required_tags(base_tags).model_id == "open-r1/codeforces"

    for key in ("model_id", "revision", "serving_mode", "prompt_version", "module", "run_kind"):
        incomplete = dict(base_tags)
        incomplete[key] = ""
        with pytest.raises(ValueError, match="Missing required run tags"):
            validate_required_tags(incomplete)

    deps, store, _ = services(tmp_path)
    mod_reg = ModuleRegistry()
    executed = False

    def _should_not_run(spec: ModuleRunSpec, svc: object) -> M1ModuleExecutor:
        nonlocal executed
        executed = True
        return M1ModuleExecutor(deps, FakeM1Inference(), FakeM1Judge())

    register_m1(mod_reg, executor_factory=_should_not_run)
    runner = ModuleRunner(deps, mod_reg)
    spec_missing_rev = ModuleRunSpec(
        module="m1",
        name="missing-rev",
        run_kind="smoke",
        model_id="open-r1/codeforces",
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
    actual = compute_codegen_metrics(sample_rows, gpu_shared=True, gpu_free_at_start_mib=24576.0)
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
    hint_metrics = compute_hint_metrics(hint_rows, gpu_shared=False, gpu_free_at_start_mib=40000.0)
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
    models = load_model_registry("configs/models.yaml")
    cfg = SweepConfig(
        module="m1",
        name_prefix="m1-sweep",
        run_kind="exploratory",
        prompt_version="m1-v1",
        benchmark="eval-codegen-v1",
        dataset_repo="guidelet/eval-codegen-v1",
        dataset_revision="c68defd4142fc5461199e1179f2559b4ae47b1ec",
        max_problems=2,
        models=["open-r1/codeforces", "open-r1/codeforces-submissions"],
        grid={"temperature": [0.2, 0.6]},
        enabled_modules=["m1"],
    )
    first_expansion = expand_sweep(cfg, models)
    second_expansion = expand_sweep(cfg, models)
    assert len(first_expansion) == 4
    assert [e.sweep_run_id for e in first_expansion] == [e.sweep_run_id for e in second_expansion]
    assert len({e.sweep_run_id for e in first_expansion}) == 4

    deps, _store, _ = services(tmp_path)
    call_count = 0

    def _counting_factory(spec: ModuleRunSpec, svc: object) -> M1ModuleExecutor:
        nonlocal call_count
        call_count += 1
        return M1ModuleExecutor(deps, FakeM1Inference(), FakeM1Judge())

    mod_reg = ModuleRegistry()
    register_m1(mod_reg, executor_factory=_counting_factory)
    runner = ModuleRunner(deps, mod_reg)
    state_file = tmp_path / "sweep_state.json"

    res1 = run_sweep(cfg, models, runner, state_store=JsonStateStore(state_file), sweep_dir=tmp_path / "sw")
    assert len(res1) == 4 and call_count == 4
    assert all(not r.skipped_resume for r in res1)

    res2 = run_sweep(cfg, models, runner, state_store=JsonStateStore(state_file), sweep_dir=tmp_path / "sw")
    assert len(res2) == 4 and call_count == 4
    assert all(r.skipped_resume for r in res2)
    assert [r.run_id for r in res2] == [r.run_id for r in res1]


def test_leaderboard_filtering_paired_bootstrap_and_dataset_separation(tmp_path: Path) -> None:
    # 1. Hand-constructed paired bootstrap examples with known outcomes
    ref_vec = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0] * 4
    cand_better = [1.0 if i % 2 == 0 else v for i, v in enumerate(ref_vec)]
    res_better_1 = paired_bootstrap_ci(cand_better, ref_vec, resamples=BOOTSTRAP_RESAMPLES, seed=42)
    res_better_2 = paired_bootstrap_ci(cand_better, ref_vec, resamples=BOOTSTRAP_RESAMPLES, seed=42)
    assert res_better_1 == res_better_2
    assert res_better_1.resamples == 10_000
    assert res_better_1.ci_low > 0.0 and res_better_1.significantly_better is True
    assert res_better_1.verdict == "tốt hơn rõ rệt"

    # Candidate with symmetric noise where 95% CI contains 0
    cand_tied = list(ref_vec)
    cand_tied[0] = 1.0
    cand_tied[1] = 0.0
    res_tied = paired_bootstrap_ci(cand_tied, ref_vec, resamples=BOOTSTRAP_RESAMPLES, seed=42)
    assert res_tied.ci_low <= 0.0 <= res_tied.ci_high
    assert res_tied.significantly_better is False
    assert res_tied.verdict == "không khác biệt rõ rệt"

    # 2. Leaderboard filtering (excludes smoke & exploratory; separates different datasets)
    store = FakeStore()

    def _add_run(
        name: str,
        run_kind: str,
        model_id: str,
        pass_at_1: float,
        latency: float,
        ds_rev: str,
        scores: dict[str, float],
        temp: float = 0.6,
    ) -> str:
        rec = store.create(
            "m1",
            {
                "module": "m1",
                "run_kind": run_kind,
                "model_id": model_id,
                "revision": "a" * 40,
                "serving_mode": "vllm",
                "prompt_version": "m1-v1",
            },
        )
        store.metrics(rec.run_id, {"pass_at_1": pass_at_1, "mean_seconds": latency})
        store.meta[rec.run_id] = {
            "config": {
                "module": "m1",
                "name": name,
                "run_kind": run_kind,
                "model_id": model_id,
                "revision": "a" * 40,
                "dataset_repo": "guidelet/eval-codegen-v1",
                "dataset_revision": ds_rev,
                "generation": {"temperature": temp, "max_tokens": 16384},
            },
            "per_problem_scores": scores,
        }
        store.terminate(rec.run_id, failed=False)
        return rec.run_id

    problems = [f"p{i:02d}" for i in range(40)]
    ref_scores = {p: (1.0 if i < 10 else 0.0) for i, p in enumerate(problems)}
    ft_scores = {p: (1.0 if i < 35 else 0.0) for i, p in enumerate(problems)}

    rev_a = "c68defd4142fc5461199e1179f2559b4ae47b1ec"
    rev_b = "d" * 40

    _add_run("smoke-run", "smoke", "model-smoke", 0.99, 0.1, rev_a, ft_scores)
    _add_run("exp-run", "exploratory", "model-exp", 0.95, 0.2, rev_a, ft_scores)
    base_id = _add_run("base-run", "baseline", "model-base", 0.25, 2.5, rev_a, ref_scores)
    ft_id = _add_run("ft-run", "finetune", "model-ft", 0.875, 1.8, rev_a, ft_scores)
    other_ds_id = _add_run("other-ds", "baseline", "model-other", 0.50, 2.0, rev_b, ref_scores)

    groups = build_leaderboard(store, module="m1", primary_metric="pass_at_1", seed=42)
    assert len(groups) == 2

    grp_a = next(g for g in groups if g.dataset_revision == rev_a)
    grp_b = next(g for g in groups if g.dataset_revision == rev_b)

    assert [e.run_id for e in grp_a.entries] == [ft_id, base_id]
    assert grp_a.entries[0].comparison is not None
    assert grp_a.entries[0].comparison.significantly_better is True
    assert grp_a.entries[0].comparison.verdict == "tốt hơn rõ rệt"
    assert grp_a.entries[0].latency_seconds == 1.8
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
    models = load_model_registry("configs/models.yaml")
    smoke_spec = load_module_run_spec("configs/m1/smoke.yaml")
    model_entry = models.get(smoke_spec.model_id)

    mod_reg = ModuleRegistry()
    register_m1(
        mod_reg,
        executor_factory=lambda _spec, svc: M1ModuleExecutor(
            svc, FakeM1Inference(), FakeM1Judge()
        ),
    )
    register_m3(mod_reg)

    host_reg = load_host_registry()
    clock = FakeClock(datetime(2026, 11, 11, 5, 40, 0, tzinfo=HCM))
    sleeper = FakeSleeper(clock)
    guard = BlackoutGuard(host_reg.get("a6000"), BlackoutPolicy(host_reg), clock, sleeper)

    runner = ModuleRunner(deps, mod_reg, guard=guard)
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

    # Smoke run MUST NOT appear in leaderboard
    lb_groups = build_leaderboard(store, module="m1", hub=hub)
    assert lb_groups == []

    # M3 skeleton must fail cleanly with "adapter M3 chưa có"
    comp_reg = load_module_registry(["m3"])
    m3_runner = ModuleRunner(deps, comp_reg)
    m3_spec = ModuleRunSpec(
        module="m3",
        name="m3-check",
        run_kind="smoke",
        model_id=model_entry.model_id,
        revision=model_entry.revision,
        serving_mode=model_entry.serving_mode,
        prompt_version="m3-v0",
        benchmark="m3-placeholder",
        publish_catalog=False,
    )
    with pytest.raises(RuntimeError, match="adapter M3 chưa có"):
        m3_runner.run(m3_spec)


def test_framework_does_not_import_modules() -> None:
    framework_dir = Path("src/gx/framework")
    for py_file in sorted(framework_dir.rglob("*.py")):
        content = py_file.read_text(encoding="utf-8")
        assert "gx.modules" not in content, f"{py_file} must not import gx.modules"
