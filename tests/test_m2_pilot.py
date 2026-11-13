"""Offline CPU & fake tests for MOD-M2-pilot v2 (two-step Phase 1, 4 levels, 16 conditions, parsers, blind CSV)."""

import ast
import csv
import io
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
import yaml

from gx.baseline.types import Completion, Generation, Judgment, Language, Problem
from gx.baseline.types import TestCase as ProblemTestCase
from gx.blackout import BlackoutGuard, JsonStateStore
from gx.composition import m2_pilot_executor, validate_m2_pilot_spec_from_composition
from gx.config import resolve_config_strategy
from gx.framework import (
    ModuleModelSpec,
    ModuleRegistry,
    ModuleRunner,
    ModuleRunSpec,
    SequentialServingPool,
    default_metric_registry,
    load_model_registry,
)
from gx.framework.runner import ParamValue, load_module_run_spec
from gx.framework.stats import wilson
from gx.gpu import GpuBudget
from gx.hosts import BlackoutPolicy, load_host_registry
from gx.modules.m2_pilot import M2PilotExecutor, extract_student_code
from gx.modules.m2_pilot import register as register_m2_pilot
from gx.modules.m2_pilot.conditions import (
    ConditionContext,
    ConditionRegistry,
    EmptyHintCondition,
    NoHintCondition,
    PreparedHint,
    default_condition_registry,
)
from gx.modules.m2_pilot.grading_export import export_manual_grading_files
from gx.modules.m2_pilot.metrics import (
    compute_m2_pilot_metrics,
    register_m2_pilot_metrics,
    sanitize_metric_key,
)
from gx.modules.m2_pilot.parsers import (
    default_output_parser_registry,
    default_system_role_registry,
    parse_diagnostic_json,
    parse_hint_json,
)
from gx.modules.m2_pilot.prompts import (
    ProblemEvidence,
    build_diagnose_variables,
    build_hint_variables,
    build_student_variables,
    load_prompt_templates,
    render_template,
)
from gx.modules.m2_pilot.sampling import (
    build_other_problem_pairing,
    select_pilot_problems,
    split_pilot_problems,
)
from gx.modules.m2_pilot.spec import compute_workload, validate_m2_pilot_spec
from gx.ports import GpuSnapshot, ServingInference, ServingProvider
from gx.run import Services
from tests.fakes import FakeClock, FakeSleeper, services

HCM = ZoneInfo("Asia/Ho_Chi_Minh")
HINT_M1 = "org/hint-alpha"
HINT_M2 = "org/hint-beta"
HINT_M3 = "org/hint-gamma"
STUDENT_M1 = "org/student-one"
STUDENT_M2 = "org/student-two"
STUDENT_M3 = "org/student-three"


def make_eval_hint_v1_problems() -> list[Problem]:
    """Build 40 deterministic problems matching guidelet/eval-hint-v1 (36 WA, 2 TLE, 2 RE)."""
    verdicts: list[str] = ["TLE", "TLE", "RE", "RE"] + ["WA"] * 36
    problems: list[Problem] = []
    for idx, verdict in enumerate(verdicts):
        pid = f"2000/{chr(65 + (idx % 6))}{idx:02d}"
        lang: Language = "cpp" if idx == 39 else "python"
        accepted = f"# AC {pid}\nprint(42)" if lang == "python" else f"// AC {pid}\nint main() {{ return 0; }}"
        incorrect = f"# BUG {pid}\nprint(0)" if lang == "python" else f"// BUG {pid}\nint main() {{ return 1; }}"
        problems.append(
            Problem(
                id=pid,
                contest_id=f"c{idx // 6}",
                contest_start=1700000000 + idx * 1000,
                rating=1200 + (idx % 6) * 200,
                statement=f"Problem {pid}: solve task respecting {{braces}} and constraints.",
                time_limit=2.0,
                memory_limit=256,
                tests=[ProblemTestCase(input=f"in_{idx}", output=f"out_{idx}")],
                source_split="verifiable",
                accepted_code=accepted,
                incorrect_code=incorrect,
                language=lang,
                submission_id=f"sub_{idx}",
                source_verdict=verdict,
                verdict="TLE" if verdict == "TLE" else ("RE" if verdict == "RE" else "WA"),
                failing_test=ProblemTestCase(input=f"fail_in_{idx}", output=f"fail_out_{idx}"),
                checker_type="tokens",
                judge_supported=True,
            )
        )
    return problems


def _write_models_yaml(path: Path, model_ids: list[str]) -> Path:
    entries = [
        {
            "model_id": mid,
            "revision": f"{(idx % 15) + 1:x}" * 40,
            "serving_mode": "vllm",
            "quantization": "fp8" if "student-one" in mid or "gamma" in mid else "none",
            "dtype": "bfloat16",
            "license_gate": False,
        }
        for idx, mid in enumerate(model_ids)
    ]
    path.write_text(yaml.safe_dump({"models": entries}), encoding="utf-8")
    return path


def _serving_cfg() -> dict[str, int | float | str | bool | None]:
    return {
        "gpu_memory_utilization": 0.45,
        "max_num_seqs": 1,
        "max_model_len": 8192,
        "sampler_backend": "pytorch",
    }


def _gen_cfg(seed: int = 100, max_tokens: int = 1024) -> dict[str, int | float | str | bool | None]:
    return {
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": 20,
        "repetition_penalty": 1.0,
        "max_tokens": max_tokens,
        "seed": seed,
    }


def _build_pilot_spec(
    *,
    hint_models: tuple[str, ...] = (HINT_M1, HINT_M2, HINT_M3),
    student_models: tuple[str, ...] = (STUDENT_M1, STUDENT_M2, STUDENT_M3),
    levels: tuple[int, ...] = (1, 2, 3, 4),
    conditions: list[str] | None = None,
    k: int = 2,
    sample_seed: int = 42,
    pair_seed: int = 43,
    grading_seed: int = 44,
    wa_sample_count: int = 16,
    other_source: str = HINT_M2,
    other_level: int = 2,
    baseline_condition: str = "no_hint",
    checkpoint_every: int = 1,
) -> ModuleRunSpec:
    parser_map = {HINT_M1: "plain", HINT_M2: "gemma_channel", HINT_M3: "think_tag"}
    role_map = {STUDENT_M3: "merge_user"}
    kwargs_map: dict[str, dict[str, int | float | str | bool | None]] = {
        HINT_M2: {"enable_thinking": False},
        HINT_M3: {"enable_thinking": False},
    }
    model_specs = [
        ModuleModelSpec(
            model_id=mid,
            role="hint",
            gpu=GpuBudget(vram_budget_gb=24.0, gpu_shared=True),
            serving=_serving_cfg(),
            generation=_gen_cfg(seed=10 + idx, max_tokens=1024),
            chat_template_kwargs=kwargs_map.get(mid, {}),
            output_parser=parser_map.get(mid, "plain"),
            system_role_mode=role_map.get(mid, "system"),
        )
        for idx, mid in enumerate(hint_models)
    ] + [
        ModuleModelSpec(
            model_id=mid,
            role="student",
            gpu=GpuBudget(vram_budget_gb=30.0, gpu_shared=False),
            serving=_serving_cfg(),
            generation=_gen_cfg(seed=200 + idx, max_tokens=4096),
            chat_template_kwargs={},
            output_parser="think_tag" if mid == STUDENT_M3 else "plain",
            system_role_mode=role_map.get(mid, "system"),
        )
        for idx, mid in enumerate(student_models)
    ]
    cond_list: list[str] = (
        conditions
        if conditions is not None
        else [
            "no_hint",
            *(f"hint:{mid}:L{lvl}" for mid in hint_models for lvl in levels),
            "empty_hint",
            "other_problem_hint",
            "fix_code_hint",
        ]
    )
    params: dict[str, ParamValue] = {
        "split": "pilot",
        "k": k,
        "wa_sample_count": wa_sample_count,
        "sample_seed": sample_seed,
        "pair_seed": pair_seed,
        "grading_seed": grading_seed,
        "levels": list(levels),
        "other_problem_hint_source": other_source,
        "other_problem_hint_level": other_level,
        "baseline_condition": baseline_condition,
        "conditions": list(cond_list),
    }
    return ModuleRunSpec(
        module="m2_pilot",
        name="m2-pilot-test",
        run_kind="exploratory",
        host="a6000",
        storage_root="/tmp/gx-test-storage",
        prompt_version="m2-pilot-v1",
        benchmark="eval-hint-v1",
        dataset_repo="guidelet/eval-hint-v1",
        dataset_revision="7c93f211f800fd2e977dc5d9465a1660099a8ddd",
        models=model_specs,
        checkpoint_every=checkpoint_every,
        parameters=params,
        metrics=["m2_pilot_quality"],
        enabled_modules=["m2_pilot"],
        publish_catalog=True,
    )


class TrackingFakeServer:
    """Fake ServingInference verifying strict single-active-server sequential execution."""

    def __init__(
        self,
        model_id: str,
        alive_models: set[str],
        history: list[tuple[str, str]],
        max_alive: list[int],
        free_mib: float,
        on_prompt: Callable[[str, str, Generation], Completion],
    ) -> None:
        self.model_id = model_id
        self.alive_models = alive_models
        self.history = history
        self.max_alive = max_alive
        self._snap: GpuSnapshot | None = None
        self._free_mib = free_mib
        self.on_prompt = on_prompt
        self.started = False

    @property
    def start_gpu_snapshot(self) -> GpuSnapshot | None:
        return self._snap

    def start(self) -> None:
        assert self.alive_models == set() or self.alive_models == {self.model_id}
        self.alive_models.add(self.model_id)
        self.max_alive[0] = max(self.max_alive[0], len(self.alive_models))
        self.started = True
        self._snap = GpuSnapshot("NVIDIA RTX A6000", 49140.0, self._free_mib, ())
        self.history.append(("start", self.model_id))

    def stop(self) -> None:
        self.started = False
        self.alive_models.discard(self.model_id)
        self.history.append(("stop", self.model_id))

    def close(self) -> None:
        self.started = False
        self.alive_models.discard(self.model_id)
        self.history.append(("close", self.model_id))

    def generate(self, prompt: str, settings: Generation) -> Completion:
        assert self.started and self.alive_models == {self.model_id}
        return self.on_prompt(self.model_id, prompt, settings)


class RejudgeFakeJudge:
    image_id = "sha256:fake-m2-judge"

    def __init__(self, mismatch_pid: str | None = None) -> None:
        self.mismatch_pid = mismatch_pid
        self.incorrect_eval_calls: list[str] = []

    def evaluate(self, problem: Problem, code: str, language: Language) -> Judgment:
        assert language == problem.language
        if code == problem.incorrect_code:
            self.incorrect_eval_calls.append(problem.id)
            v = "RE" if (self.mismatch_pid == problem.id and problem.verdict != "RE") else (problem.verdict or "WA")
            return Judgment(v, problem.failing_test, actual=f"actual_out_{problem.id}")
        if "PASS_TOKEN" in code or f"# AC {problem.id}" in code or f"// AC {problem.id}" in code:
            return Judgment("AC", None, actual="ok")
        return Judgment("WA", problem.failing_test, actual="wrong")


def _make_tracking_pool(
    model_ids: list[str],
    alive_models: set[str],
    history: list[tuple[str, str]],
    max_alive: list[int],
    on_prompt: Callable[[str, str, Generation], Completion],
) -> SequentialServingPool:
    def _build_factory(mid: str, free_mib: float) -> Callable[[], ServingInference]:
        def _create() -> ServingInference:
            return TrackingFakeServer(mid, alive_models, history, max_alive, free_mib, on_prompt)

        return _create

    return SequentialServingPool(
        {mid: _build_factory(mid, 42000.0 + idx * 50.0) for idx, mid in enumerate(model_ids)}
    )


def test_m2_pilot_stratified_sampling_splits_and_derangement_are_deterministic() -> None:
    problems = make_eval_hint_v1_problems()
    splits = split_pilot_problems(problems, sample_seed=42, wa_count=16)
    sel_tune = select_pilot_problems(list(reversed(problems)), sample_seed=42, wa_count=16, split="tune")
    sel_other = select_pilot_problems(problems, sample_seed=99, wa_count=16)

    assert len(splits.pilot) == 20
    assert len(splits.tune) == 20
    assert [p.id for p in splits.tune] == [p.id for p in sel_tune]
    assert {p.id for p in splits.pilot}.isdisjoint({p.id for p in splits.tune})
    assert {p.id for p in splits.pilot if p.verdict in {"TLE", "RE"}} == {
        p.id for p in problems if p.verdict in {"TLE", "RE"}
    }
    assert sum(1 for p in splits.pilot if p.verdict == "WA") == 16
    assert sum(1 for p in splits.tune if p.verdict == "WA") == 20
    assert [p.id for p in splits.pilot] != [p.id for p in sel_other]

    ids = [p.id for p in splits.pilot]
    pairing = build_other_problem_pairing(ids, pair_seed=43)
    assert len(pairing) == 20
    assert all(dst != src for src, dst in pairing.items())
    assert set(pairing.values()) == set(ids)

    bad = problems[0].model_copy(update={"accepted_code": ""})
    with pytest.raises(ValueError, match="accepted_code"):
        select_pilot_problems([bad, *problems[1:]], sample_seed=42, wa_count=16)


def test_m2_pilot_workload_calculation_matches_spec() -> None:
    workload = compute_workload(
        n_problems=20,
        k=4,
        n_hint_models=3,
        n_levels=4,
        n_student_models=3,
        n_conditions=16,
    )
    assert workload == {
        "diagnose_generations": 60,
        "hint_generations": 240,
        "student_generations": 3840,
        "judge_evaluations": 3840,
        "total_units": 4140,
    }


def test_m2_pilot_parsers_strategies_and_student_code_extraction() -> None:
    parsers = default_output_parser_registry()
    assert parsers.get("plain").parse(" hello ").content == "hello"
    think_ok = parsers.get("think_tag").parse("<think>abc</think>\n{\"a\": 1}")
    assert think_ok.valid and think_ok.content == '{"a": 1}' and think_ok.reasoning == "abc"
    assert not parsers.get("think_tag").parse("<think>unclosed").valid
    gemma_ok = parsers.get("gemma_channel").parse("<|channel>thought\ndraft<channel|>\nout")
    assert gemma_ok.valid and gemma_ok.content == "out" and gemma_ok.reasoning == "draft"
    assert not parsers.get("gemma_channel").parse("<|channel>thought\nunclosed").valid

    roles = default_system_role_registry()
    _, sys_msgs = roles.get("system").build_messages("SYS", "USR")
    assert sys_msgs == [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USR"}]
    _, merged_msgs = roles.get("merge_user").build_messages("SYS", "USR")
    assert merged_msgs == [{"role": "user", "content": "SYS\n\nUSR"}]

    diag_json = '{"issue_id":"I1","status":"supported","requirement_at_risk":"bounds","relevant_region":"line 2","evidence_ids":["E1"],"diagnostic_summary":"off by one"}'
    assert parse_diagnostic_json(f"```json\n{diag_json}\n```") is not None
    assert parse_hint_json('{"status":"ok","level":"L2","hint":"Xem lại dòng 2"}', "L2") is not None
    assert parse_hint_json('{"status":"ok","level":"L1","hint":"wrong level"}', "L2") is None

    # Student extractor supports both unfenced source code (requested by prompt) and fenced code
    assert extract_student_code("print(42)", "python") == "print(42)"
    assert extract_student_code("```python\nprint(42)\n```", "python") == "print(42)"
    assert extract_student_code("int main() { return 0; }", "cpp") == "int main() { return 0; }"
    assert extract_student_code("", "python") is None
    assert extract_student_code("```python\nunclosed", "python") is None


def test_m2_pilot_end_to_end_two_step_phase1_all_conditions_mismatch_and_blind_csv(
    tmp_path: Path,
) -> None:
    deps, store, hub = services(tmp_path)
    snapshot_dir = tmp_path / "eval_hint_snapshot"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    problems = make_eval_hint_v1_problems()
    (snapshot_dir / "problems.json").write_text(json.dumps([p.model_dump() for p in problems]), encoding="utf-8")
    hub.snapshot_path = snapshot_dir

    models = load_model_registry(
        _write_models_yaml(tmp_path / "models.yaml", [HINT_M1, HINT_M2, HINT_M3, STUDENT_M1, STUDENT_M2, STUDENT_M3])
    )
    pilot_selected = select_pilot_problems(problems, sample_seed=42, wa_count=16)
    mismatch_pid = pilot_selected[0].id
    uncertain_pid = pilot_selected[1].id
    invalid_hint_pid = pilot_selected[2].id
    code_hint_pid = pilot_selected[3].id
    judge = RejudgeFakeJudge(mismatch_pid=mismatch_pid)
    spec = _build_pilot_spec(k=1)

    alive_models: set[str] = set()
    history: list[tuple[str, str]] = []
    max_alive = [0]
    recorded: list[tuple[str, str, Generation]] = []

    def on_prompt(model_id: str, prompt_text: str, settings: Generation) -> Completion:
        recorded.append((model_id, prompt_text, settings))
        assert settings.messages is not None
        pid = prompt_text.split("Problem ", 1)[1].split(":", 1)[0]
        if model_id in {HINT_M1, HINT_M2, HINT_M3}:
            assert f"actual_out_{pid}" in prompt_text
            if "<requested_level>" not in prompt_text:
                status = "uncertain" if (model_id == HINT_M1 and pid == uncertain_pid) else "supported"
                payload = json.dumps({
                    "issue_id": "I1",
                    "status": status,
                    "requirement_at_risk": "bounds",
                    "relevant_region": "line 2",
                    "evidence_ids": ["E1"],
                    "diagnostic_summary": f"Diag for {pid}",
                })
                wrapped = f"<|channel>thought\ndraft<channel|>\n{payload}" if model_id == HINT_M2 else payload
                return Completion(text=wrapped, tokens=25, seconds=0.5, peak_vram_mib=18000.0)
            lvl = prompt_text.split("<requested_level>", 1)[1].split("</requested_level>", 1)[0]
            if model_id == HINT_M3 and pid == invalid_hint_pid and lvl == "L1":
                return Completion(text="not json", tokens=10, seconds=0.2, finish_reason="length")
            hint_msg = (
                f"HINT::{model_id}::{pid}::{lvl} ```python\npass\n```"
                if model_id == HINT_M2 and pid == code_hint_pid and lvl == "L3"
                else f"HINT::{model_id}::{pid}::{lvl}"
            )
            payload = json.dumps({"status": "ok", "level": lvl, "hint": hint_msg})
            text = f"<think>t</think>\n{payload}" if model_id == HINT_M3 else payload
            return Completion(text=text, tokens=30, seconds=1.0, peak_vram_mib=18500.0)

        # Student: ensure NO failing test leakage & test both merge_user and unfenced python code
        assert "fail_in_" not in prompt_text and "fail_out_" not in prompt_text and "actual_out_" not in prompt_text
        if model_id == STUDENT_M3:
            assert len(settings.messages) == 1 and settings.messages[0]["role"] == "user"
        else:
            assert [m["role"] for m in settings.messages] == ["system", "user"]
        hint_avail = '<hint available="true">' in prompt_text
        if not hint_avail:
            body = "FAIL_TOKEN"
        elif f"# AC {pid}" in prompt_text or f"// AC {pid}" in prompt_text or HINT_M1 in prompt_text:
            body = f"PASS_TOKEN_{pid}"
        else:
            body = "FAIL_TOKEN"
        return Completion(text=body, tokens=40, seconds=2.0, peak_vram_mib=25000.0)

    pool = _make_tracking_pool(
        [HINT_M1, HINT_M2, HINT_M3, STUDENT_M1, STUDENT_M2, STUDENT_M3],
        alive_models,
        history,
        max_alive,
        on_prompt,
    )
    metric_reg = default_metric_registry()
    register_m2_pilot_metrics(metric_reg)
    mod_reg = ModuleRegistry()
    prompts_root = Path("prompts/m2_pilot")
    cond_reg = default_condition_registry([HINT_M1, HINT_M2, HINT_M3], [1, 2, 3, 4])
    parser_reg = default_output_parser_registry()
    role_reg = default_system_role_registry()

    def _exec_factory(_s: ModuleRunSpec, svc: Services, p: ServingProvider | None = None) -> M2PilotExecutor:
        return M2PilotExecutor(
            svc,
            p or pool,
            judge,
            metric_reg,
            model_registry=models,
            prompts_dir=prompts_root,
            condition_registry=cond_reg,
            output_parser_registry=parser_reg,
            system_role_registry=role_reg,
        )

    register_m2_pilot(
        mod_reg,
        pool_executor_factory=_exec_factory,
        prompts_dir=prompts_root,
        condition_registry=cond_reg,
        output_parser_registry=parser_reg,
        system_role_registry=role_reg,
    )
    runner = ModuleRunner(
        replace(deps, clock=FakeClock(datetime(2026, 11, 13, 1, 0, 0, tzinfo=HCM))),
        mod_reg,
        models=models,
        serving_provider=pool,
    )
    run_dir, metrics, run_id = runner.run(spec)

    assert max_alive[0] == 1 and alive_models == set()
    assert [mid for ev, mid in history if ev == "start"] == [HINT_M1, HINT_M2, HINT_M3, STUDENT_M1, STUDENT_M2, STUDENT_M3]
    assert ("guidelet/eval-hint-v1", "7c93f211f800fd2e977dc5d9465a1660099a8ddd") in hub.snapshot_calls
    assert len(judge.incorrect_eval_calls) == 20  # rejudged once per selected problem
    assert metrics["verdict_mismatch_count"] == 1.0
    mismatch_art = json.loads((run_dir / "artifact" / "verdict_mismatch.json").read_text("utf-8"))
    assert mismatch_art["count"] == 1 and mismatch_art["mismatches"][0]["problem_id"] == mismatch_pid

    # 1 uncertain diagnosis on HINT_M1 -> 4 skipped levels (still counted in 240 hint_n!)
    assert metrics["diagnose_n"] == 60.0
    assert metrics["hint_n"] == 240.0
    assert metrics["student_n"] == float(20 * 16 * 1 * 3)
    h1_key = sanitize_metric_key(HINT_M1)
    h2_key = sanitize_metric_key(HINT_M2)
    h3_key = sanitize_metric_key(HINT_M3)
    assert metrics[f"hint_coverage_ok.{h1_key}.L2"] == pytest.approx(19 / 20)
    assert metrics[f"hint_coverage_insufficient_evidence.{h1_key}.L2"] == pytest.approx(1 / 20)
    assert metrics[f"hint_coverage_invalid_output.{h3_key}.L1"] == pytest.approx(1 / 20)
    assert metrics[f"hint_code_block_rate.{h2_key}.L3"] == pytest.approx(1 / 20)
    assert metrics[f"max_tokens_truncated_rate.{h3_key}"] == pytest.approx(1 / (20 + 80))
    assert metrics[f"gpu_free_at_start_mib.{sanitize_metric_key(STUDENT_M3)}"] == 42250.0
    # Refused HINT_M1 L2 on uncertain_pid made student get available="false"
    uncertain_student_prompts = [
        p for m, p, _g in recorded
        if m == STUDENT_M1 and f"Problem {uncertain_pid}:" in p and '<hint available="false">' in p
    ]
    # no_hint + 4 refused HINT_M1 levels = 5 prompts with available="false" for uncertain_pid on STUDENT_M1
    assert len(uncertain_student_prompts) == 5
    # Exact AC gain check (HINT_M1 L1..L4 pass 19/20, no_hint 0/20)
    s1_key = sanitize_metric_key(STUDENT_M1)
    h1_l1 = sanitize_metric_key(f"hint:{HINT_M1}:L1")
    lo_exp, hi_exp = wilson(19, 20)
    assert metrics[f"ac.{s1_key}.{h1_l1}"] == pytest.approx(19 / 20)
    assert metrics[f"ac_gain.{s1_key}.{h1_l1}"] == pytest.approx(19 / 20)
    assert metrics[f"wilson_low.{s1_key}.{h1_l1}"] == pytest.approx(lo_exp)
    assert metrics[f"wilson_high.{s1_key}.{h1_l1}"] == pytest.approx(hi_exp)
    assert store.get(run_id).tags["run_kind"] == "exploratory"

    selected_art = json.loads((run_dir / "artifact" / "selected_problems.json").read_text("utf-8"))
    assert len(selected_art["splits"]["pilot"]) == 20 and len(selected_art["splits"]["tune"]) == 20

    # Stratified 40 blind grading hints across 12 (model, level) strata
    grading_rows = list(csv.DictReader(io.StringIO((run_dir / "artifact" / "manual_grading_hints.csv").read_text("utf-8"))))
    assert len(grading_rows) == 40
    for col in ("HCorrect", "HInformative", "HConceal", "HComprehensible", "HOverall", "verbal_patch_leak", "level_adherence"):
        assert all(r[col] == "" for r in grading_rows)
    assert "model_id" not in grading_rows[0] and "level" not in grading_rows[0]
    decode = json.loads((run_dir / "artifact" / "manual_grading_decode_key.json").read_text("utf-8"))
    strata_counts = Counter((item["hint_model"], item["level"]) for item in decode["items"])
    assert len(strata_counts) == 12 and all(c in {3, 4} for c in strata_counts.values())


def test_m2_pilot_manual_grading_csv_never_contains_model_or_level_in_serialized_bytes(tmp_path: Path) -> None:
    deps, _, _ = services(tmp_path)
    problems = select_pilot_problems(make_eval_hint_v1_problems(), sample_seed=42, wa_count=16)
    hint_rows = [
        {
            "model_id": mid,
            "problem_id": p.id,
            "level": lvl,
            "prompt_version": f"pv-{mid}",
            "hint_status": "ok",
            "hint": f"Gợi ý học thuật cho bài {p.id}",
        }
        for mid in (HINT_M1, HINT_M2, HINT_M3)
        for lvl in (1, 2, 3, 4)
        for p in problems
    ]
    run_dir = tmp_path / "run"
    deps.storage.mkdir(run_dir / "artifact")
    exp = export_manual_grading_files(hint_rows, {p.id: p for p in problems}, grading_seed=77, storage=deps.storage, directory=run_dir)
    csv_raw = exp.csv_path.read_text("utf-8")
    for secret in (HINT_M1, HINT_M2, HINT_M3, "pv-", "L1", "L2", "L3", "L4"):
        assert secret not in csv_raw
    assert len(list(csv.DictReader(io.StringIO(csv_raw)))) == 40


def test_m2_pilot_custom_condition_strategy_and_blackout_pause_resume(tmp_path: Path) -> None:
    deps, _, hub = services(tmp_path)
    snapshot_dir = tmp_path / "eval_hint_snapshot"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    problems = make_eval_hint_v1_problems()
    (snapshot_dir / "problems.json").write_text(json.dumps([p.model_dump() for p in problems]), encoding="utf-8")
    hub.snapshot_path = snapshot_dir

    class UpperCaseHintCondition:
        name = "custom_upper_hint"
        is_baseline = False

        def prepare(self, ctx: ConditionContext) -> PreparedHint:
            return PreparedHint(available=True, hint_text=ctx.hints_by_key[(HINT_M1, ctx.problem.id, 1)].hint.upper(), hint_status="ok")

    models = load_model_registry(_write_models_yaml(tmp_path / "models.yaml", [HINT_M1, STUDENT_M1]))
    cond_reg = default_condition_registry([HINT_M1], [1])
    cond_reg.register_strategy(UpperCaseHintCondition())
    parser_reg = default_output_parser_registry()
    role_reg = default_system_role_registry()
    spec = _build_pilot_spec(
        hint_models=(HINT_M1,),
        student_models=(STUDENT_M1,),
        levels=(1,),
        conditions=["no_hint", f"hint:{HINT_M1}:L1", "custom_upper_hint"],
        k=1,
        wa_sample_count=1,
        other_source=HINT_M1,
        other_level=1,
    )

    alive_models: set[str] = set()
    history: list[tuple[str, str]] = []
    max_alive = [0]
    prompts_seen: list[str] = []
    judge = RejudgeFakeJudge()
    clock = FakeClock(datetime(2026, 11, 13, 5, 25, 0, tzinfo=HCM))
    sleeper = FakeSleeper(clock)
    call_count = [0]
    crash_on_student = [True]

    def on_prompt(model_id: str, prompt_text: str, _settings: Generation) -> Completion:
        prompts_seen.append(prompt_text)
        call_count[0] += 1
        if call_count[0] == 3:  # Inside Phase 1 -> approach a6000 06:00 blackout window!
            clock.set(datetime(2026, 11, 13, 5, 31, 0, tzinfo=HCM))
        if model_id == HINT_M1:
            if "<requested_level>" not in prompt_text:
                return Completion(
                    text='{"issue_id":"I","status":"supported","requirement_at_risk":"r","relevant_region":"l","evidence_ids":["E1"],"diagnostic_summary":"d"}',
                    tokens=10,
                    seconds=0.1,
                )
            return Completion(text='{"status":"ok","level":"L1","hint":"lower hint"}', tokens=10, seconds=0.1)
        if crash_on_student[0]:
            raise RuntimeError("simulated interruption before student completion")
        return Completion(text="PASS_TOKEN" if "LOWER HINT" in prompt_text else "FAIL_TOKEN", tokens=10, seconds=0.1)

    pool = _make_tracking_pool([HINT_M1, STUDENT_M1], alive_models, history, max_alive, on_prompt)
    metric_reg = default_metric_registry()
    register_m2_pilot_metrics(metric_reg)
    mod_reg = ModuleRegistry()
    prompts_root = Path("prompts/m2_pilot")

    def _exec_1(_s: ModuleRunSpec, svc: Services, p: ServingProvider | None = None) -> M2PilotExecutor:
        return M2PilotExecutor(
            svc,
            p or pool,
            judge,
            metric_reg,
            model_registry=models,
            prompts_dir=prompts_root,
            condition_registry=cond_reg,
            output_parser_registry=parser_reg,
            system_role_registry=role_reg,
        )

    register_m2_pilot(
        mod_reg,
        pool_executor_factory=_exec_1,
        prompts_dir=prompts_root,
        condition_registry=cond_reg,
        output_parser_registry=parser_reg,
        system_role_registry=role_reg,
    )
    host_reg = load_host_registry("configs/hosts.yaml")
    state = JsonStateStore(tmp_path / "blackout.json")
    guard = BlackoutGuard(host_reg.get("a6000"), BlackoutPolicy(host_reg), clock, sleeper)
    runner = ModuleRunner(
        replace(deps, clock=clock, sleeper=sleeper),
        mod_reg,
        models=models,
        serving_provider=pool,
        guard=guard,
    )
    with pytest.raises(RuntimeError, match="simulated interruption"):
        runner.run(spec, state_store=state)
    # Blackout pause stopped HINT_M1, reloaded it once window cleared at 12:00, then closed for STUDENT_M1
    assert history.count(("stop", HINT_M1)) >= 1
    assert history.count(("close", HINT_M1)) >= 1
    assert history.count(("start", HINT_M1)) >= 2
    assert len(judge.incorrect_eval_calls) == 5  # 4 TLE/RE + 1 WA

    # Find interrupted run directory and resume -> must reuse cached evidence & disk hints without re-running Phase 1!
    run_dirs = list((tmp_path / "runs" / "m2_pilot").iterdir())
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    crash_on_student[0] = False
    clock.set(datetime(2026, 11, 13, 13, 0, 0, tzinfo=HCM))
    resumed_prompts: list[str] = []

    def on_resumed(mm: str, pt: str, g: Generation) -> Completion:
        resumed_prompts.append(pt)
        return on_prompt(mm, pt, g)

    pool2 = _make_tracking_pool([HINT_M1, STUDENT_M1], alive_models, history, max_alive, on_resumed)
    guard2 = BlackoutGuard(host_reg.get("a6000"), BlackoutPolicy(host_reg), clock, sleeper)
    mod_reg2 = ModuleRegistry()

    def _exec_2(_s: ModuleRunSpec, svc: Services, p: ServingProvider | None = None) -> M2PilotExecutor:
        return M2PilotExecutor(
            svc,
            p or pool2,
            judge,
            metric_reg,
            model_registry=models,
            prompts_dir=prompts_root,
            condition_registry=cond_reg,
            output_parser_registry=parser_reg,
            system_role_registry=role_reg,
        )

    register_m2_pilot(
        mod_reg2,
        pool_executor_factory=_exec_2,
        prompts_dir=prompts_root,
        condition_registry=cond_reg,
        output_parser_registry=parser_reg,
        system_role_registry=role_reg,
    )
    _, metrics2, _ = ModuleRunner(
        replace(deps, clock=clock, sleeper=sleeper),
        mod_reg2,
        models=models,
        serving_provider=pool2,
        guard=guard2,
    ).run(spec, run_dir=run_dir, state_store=state)
    assert len(judge.incorrect_eval_calls) == 5  # Cached evidence reused on resume
    assert len(resumed_prompts) == 15  # 5 problems * 3 conditions * k=1
    assert all("<requested_level>" not in p and "<observed_verdict>" not in p for p in resumed_prompts)
    assert metrics2[f"ac.{sanitize_metric_key(STUDENT_M1)}.custom_upper_hint"] == pytest.approx(1.0)


def test_m2_pilot_real_configs_prompts_and_validation_errors(tmp_path: Path) -> None:
    model_registry = load_model_registry("configs/models.yaml")
    parser_reg = default_output_parser_registry()
    role_reg = default_system_role_registry()
    configs_to_check = [
        Path("configs/m2_pilot/pilot.yaml"),
        Path("configs/m2_pilot/smoke_llama_3_1_8b.yaml"),
        Path("configs/m2_pilot/smoke_gemma_4_12b.yaml"),
        Path("configs/m2_pilot/smoke_qwen3_8_27b.yaml"),
        Path("configs/m2_pilot/smoke_qwen3_coder_30b.yaml"),
        Path("configs/m2_pilot/smoke_granite_4_2_8b.yaml"),
        Path("configs/m2_pilot/smoke_seed_coder_8b.yaml"),
    ]
    for cfg_path in configs_to_check:
        spec = load_module_run_spec(cfg_path)
        assert spec.enabled_modules == ["m2_pilot"]
        assert spec.parameters.get("baseline_condition") == "no_hint"
        cond_reg = default_condition_registry([e.model_id for e in spec.models if e.role == "hint"], [1, 2, 3, 4])
        validate_m2_pilot_spec(
            spec,
            model_registry=model_registry,
            condition_registry=cond_reg,
            output_parser_registry=parser_reg,
            system_role_registry=role_reg,
        )
        validate_m2_pilot_spec_from_composition(spec, model_registry=model_registry)
        strategy, _, raw = resolve_config_strategy(cfg_path)
        assert strategy.wrap_runner(["bash", "scripts/unit_run.sh", str(cfg_path)])[:3] == ["sg", "docker", "-c"]
        assert strategy.gpu_budget(cfg_path, raw).vram_budget_gb >= 20.0

    templates = load_prompt_templates(Path("prompts/m2_pilot"), "m2-pilot-v1")
    prob = make_eval_hint_v1_problems()[0]
    ev = ProblemEvidence(
        problem_id=prob.id,
        dataset_verdict="TLE",
        rejudged_verdict="TLE",
        failing_input="in",
        expected_output="out",
        actual_output="tle",
        mismatch=False,
    )
    rendered_diag = render_template(templates.diagnose_system, build_diagnose_variables(prob, ev))
    assert "Python 3" in rendered_diag and "{{" not in rendered_diag
    rec = parse_diagnostic_json('{"issue_id":"I1","status":"supported","requirement_at_risk":"time","relevant_region":"loop","evidence_ids":["E1"],"diagnostic_summary":"slow"}')
    assert rec is not None
    rendered_hint = render_template(templates.hint_user, build_hint_variables(prob, ev, rec, 2))
    assert "<requested_level>L2</requested_level>" in rendered_hint and "{{" not in rendered_hint
    rendered_stu = render_template(templates.student_user, build_student_variables(prob, PreparedHint(False, "")))
    assert "fail_in_" not in rendered_stu and "{{" not in rendered_stu

    base = _build_pilot_spec()
    bad_gen = dict(base.models[0].generation, temperature="<chưa chốt>")
    base_conds = default_condition_registry([HINT_M1, HINT_M2, HINT_M3], [1, 2, 3, 4])
    with pytest.raises(ValueError, match="Q3"):
        validate_m2_pilot_spec(
            base.model_copy(update={"models": [base.models[0].model_copy(update={"generation": bad_gen}), *base.models[1:]]}),
            condition_registry=base_conds,
            output_parser_registry=parser_reg,
            system_role_registry=role_reg,
        )
    with pytest.raises(ValueError, match="Q4"):
        load_prompt_templates(tmp_path / "missing_prompts", "m2-pilot-v1")


def test_m2_pilot_v1_requires_registries_and_prompts_dir_outside_composition(tmp_path: Path) -> None:
    deps, _, _ = services(tmp_path)
    pool = _make_tracking_pool([], set(), [], [0], lambda *_: Completion(text="ok", tokens=1, seconds=0.1))
    judge = RejudgeFakeJudge()
    metric_reg = default_metric_registry()
    spec = _build_pilot_spec()

    with pytest.raises(TypeError):
        M2PilotExecutor(deps, pool, judge, metric_reg)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        validate_m2_pilot_spec(spec)  # type: ignore[call-arg]

    models_path = _write_models_yaml(
        tmp_path / "models.yaml",
        [HINT_M1, HINT_M2, HINT_M3, STUDENT_M1, STUDENT_M2, STUDENT_M3],
    )
    executor = m2_pilot_executor(spec, deps, pool, judge, models_path=models_path)
    assert executor.prompts_dir == Path("prompts/m2_pilot")

    for src_file in (Path("src/gx/modules/m2_pilot/__init__.py"), Path("src/gx/modules/m2_pilot/spec.py")):
        src = src_file.read_text("utf-8")
        assert "default_output_parser_registry" not in src
        assert "default_system_role_registry" not in src
        assert "default_condition_registry" not in src
        assert "_default_prompts_dir" not in src


def test_m2_pilot_v2_baseline_condition_and_is_baseline_validation() -> None:
    metrics_src = Path("src/gx/modules/m2_pilot/metrics.py").read_text("utf-8")
    assert '"no_hint"' not in metrics_src and "'no_hint'" not in metrics_src

    rows = [
        {
            "unit_id": "s1",
            "phase": "student",
            "model_id": STUDENT_M1,
            "condition": "empty_hint",
            "ac": False,
            "parse_ok": True,
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "seconds": 1.0,
            "finish_reason": "stop",
        },
        {
            "unit_id": "s2",
            "phase": "student",
            "model_id": STUDENT_M1,
            "condition": "empty_hint",
            "ac": True,
            "parse_ok": True,
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "seconds": 1.0,
            "finish_reason": "stop",
        },
        {
            "unit_id": "s3",
            "phase": "student",
            "model_id": STUDENT_M1,
            "condition": "fix_code_hint",
            "ac": True,
            "parse_ok": True,
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "seconds": 1.0,
            "finish_reason": "stop",
        },
    ]
    out = compute_m2_pilot_metrics(rows, baseline_condition="empty_hint")
    s1 = sanitize_metric_key(STUDENT_M1)
    assert out[f"ac_gain.{s1}.empty_hint"] == pytest.approx(0.0)
    assert out[f"ac_gain.{s1}.fix_code_hint"] == pytest.approx(0.5)

    empty_only_reg = ConditionRegistry()
    empty_only_reg.register_strategy(EmptyHintCondition())
    with pytest.raises(ValueError, match="exact one baseline"):
        compute_m2_pilot_metrics(rows, condition_registry=empty_only_reg)

    class SecondBaseline:
        name = "second_base"
        is_baseline = True

        def prepare(self, ctx: ConditionContext) -> PreparedHint:
            _ = ctx
            return PreparedHint(available=False, hint_text="", hint_status="na")

    two_base_reg = ConditionRegistry()
    two_base_reg.register_strategy(NoHintCondition())
    two_base_reg.register_strategy(SecondBaseline())
    with pytest.raises(ValueError, match="exact one baseline"):
        compute_m2_pilot_metrics(rows, condition_registry=two_base_reg)

    with pytest.raises(ValueError, match="Baseline condition is required"):
        compute_m2_pilot_metrics(rows)

    spec_missing_base = _build_pilot_spec()
    params_no_base = dict(spec_missing_base.parameters)
    del params_no_base["baseline_condition"]
    cond_reg = default_condition_registry([HINT_M1, HINT_M2, HINT_M3], [1, 2, 3, 4])
    with pytest.raises(ValueError, match="baseline_condition"):
        validate_m2_pilot_spec(
            spec_missing_base.model_copy(update={"parameters": params_no_base}),
            condition_registry=cond_reg,
            output_parser_registry=default_output_parser_registry(),
            system_role_registry=default_system_role_registry(),
        )
    with pytest.raises(ValueError, match="Unknown hint condition"):
        validate_m2_pilot_spec(
            _build_pilot_spec(baseline_condition="not_registered"),
            condition_registry=cond_reg,
            output_parser_registry=default_output_parser_registry(),
            system_role_registry=default_system_role_registry(),
        )


def test_m2_pilot_v3_strict_row_and_artifact_accessors_fail_on_missing_keys(tmp_path: Path) -> None:
    bad_hint_row = {
        "unit_id": "hint|m1|p1|L1",
        "phase": "hint",
        "model_id": HINT_M1,
        "level": 1,
        "has_code_block": False,
        "finish_reason": "stop",
        "completion_tokens": 12,
        "seconds": 0.5,
    }
    with pytest.raises(ValueError, match="hint_status.*hint\\|m1\\|p1\\|L1"):
        compute_m2_pilot_metrics([bad_hint_row], baseline_condition="no_hint")

    prob = make_eval_hint_v1_problems()[0]
    deps, _, _ = services(tmp_path)
    with pytest.raises(ValueError, match="hint_status"):
        export_manual_grading_files(
            [{"unit_id": "u1", "model_id": HINT_M1, "problem_id": prob.id, "level": 1, "hint": "x", "prompt_version": "m2-pilot-v1"}],
            {prob.id: prob},
            grading_seed=44,
            storage=deps.storage,
            directory=tmp_path / "exp",
        )

    student_no_baseline = [
        {
            "unit_id": "student|s1|p1|empty_hint|0",
            "phase": "student",
            "model_id": STUDENT_M1,
            "condition": "empty_hint",
            "ac": True,
            "parse_ok": True,
            "prompt_tokens": 5,
            "completion_tokens": 10,
            "seconds": 0.2,
            "finish_reason": "stop",
        }
    ]
    with pytest.raises(ValueError, match=f"Missing baseline condition 'no_hint' for student model {STUDENT_M1!r}"):
        compute_m2_pilot_metrics(student_no_baseline, baseline_condition="no_hint")

    student_missing_tokens = [
        {
            "unit_id": "student|s1|p1|no_hint|0",
            "phase": "student",
            "model_id": STUDENT_M1,
            "condition": "no_hint",
            "ac": True,
            "parse_ok": True,
            "prompt_tokens": 5,
            "seconds": 0.2,
            "finish_reason": "stop",
        }
    ]
    with pytest.raises(ValueError, match="completion_tokens.*student\\|s1\\|p1\\|no_hint\\|0"):
        compute_m2_pilot_metrics(student_missing_tokens, baseline_condition="no_hint")

    spec = _build_pilot_spec(
        hint_models=(HINT_M1,),
        student_models=(STUDENT_M1,),
        levels=(1,),
        conditions=["no_hint"],
        other_source=HINT_M1,
        other_level=1,
    )
    models_path = _write_models_yaml(tmp_path / "models.yaml", [HINT_M1, STUDENT_M1])
    pool = _make_tracking_pool([HINT_M1, STUDENT_M1], set(), [], [0], lambda *_: Completion(text="x", tokens=1, seconds=0.1))
    executor = m2_pilot_executor(spec, deps, pool, RejudgeFakeJudge(), models_path=models_path)
    run_dir = tmp_path / "bad_mismatch"
    (run_dir / "artifact").mkdir(parents=True)
    (run_dir / "artifact" / "verdict_mismatch.json").write_text('{"mismatches": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="count"):
        executor.compute_metrics([], spec, run_dir, deps.tracking("m2_pilot"))


def test_architecture_layer_and_function_length_invariants() -> None:
    adapter_violations: list[str] = []
    length_violations: list[str] = []
    checked_roots = [
        Path("src/gx/modules/m2_pilot"),
        Path("src/gx/framework/serving.py"),
    ]
    for path in sorted(Path("src/gx").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.as_posix()
        if not (rel.startswith("src/gx/adapters/") or rel == "src/gx/composition.py"):
            for node in ast.walk(tree):
                if isinstance(node, ast.Import) and any(a.name == "gx.adapters" or a.name.startswith("gx.adapters.") for a in node.names):
                    adapter_violations.append(rel)
                if isinstance(node, ast.ImportFrom) and node.module and (node.module == "gx.adapters" or node.module.startswith("gx.adapters.")):
                    adapter_violations.append(rel)
        if any(path == p or p in path.parents for p in checked_roots):
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    assert node.end_lineno is not None
                    if (node.end_lineno - node.lineno + 1) > 60:
                        length_violations.append(f"{rel}:{node.name}")
    assert adapter_violations == []
    assert length_violations == []
