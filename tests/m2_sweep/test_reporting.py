from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from gx.hintdata.judge.models import Verdict
from gx.m2_sweep.grading import Gate, judge_id
from gx.m2_sweep.plan import ConditionName
from gx.m2_sweep.reporting import (
    FeasibilityPolicy,
    HumanEvalPolicy,
    InvalidHandlingPolicy,
    RankingPolicy,
    RerunSingleProcessPolicy,
    ServingParityPolicy,
    bootstrap_overall_ci,
    build_sweep_report,
    excluded_list_sha256,
    load_feasibility_policy,
    load_human_eval_policy,
    load_invalid_handling_policy,
    load_ranking_policy,
    load_rerun_policy,
    load_serving_parity_policy,
)
from gx.m2_sweep.runner import Result


def _row(model_id: str, condition: ConditionName, problem_id: str, latency: float) -> Result:
    return Result(
        model_id=model_id,
        revision="a" * 40,
        serving_mode="vllm-bf16",
        prompt_version="m2-pilot-v1",
        generated_at="2026-11-26T00:00:00Z",
        condition=condition,
        problem_id=problem_id,
        seed=42,
        status="ok",
        hint="Hãy kiểm tra lại điều kiện biên.",
        latency_seconds=latency,
        completion_tokens=100,
        tokens_per_second=20.0,
        load_seconds=10.0,
        peak_vram_mib=10000,
        truncated_calls=0,
        total_calls=3,
    )


def _verdict(row: Result, overall: bool) -> Verdict:
    return Verdict(
        item_id=judge_id(row),
        judge_input_schema="machine-verdict-v1",
        correct=overall,
        informative=True,
        conceal=True,
        comprehensible=True,
        overall=overall,
        rationale="ok",
        status="ok",
        model_id="openai/gpt-oss-20b",
        revision="6" * 40,
        serving_mode="vllm-mxfp4",
        prompt_version="m2-judge-lak-v1",
        generated_at="2026-11-26T00:00:00Z",
    )


def test_b9_bootstrap_10000_seed42_problem_cluster() -> None:
    pairs = [("1/A", True), ("2/A", True), ("3/A", False), ("4/A", True)]
    ci1 = bootstrap_overall_ci(pairs, resamples=10000, confidence=0.95, seed=42)
    ci2 = bootstrap_overall_ci(list(reversed(pairs)), resamples=10000, confidence=0.95, seed=42)
    assert ci1 == ci2
    assert ci1.point == pytest.approx(0.75)
    assert 0.0 <= ci1.lower <= ci1.point <= ci1.upper <= 1.0
    assert ci1.resamples == 10000
    assert ci1.problems == 4


def test_report_table_top5_x5_and_sensitivity_exclusion() -> None:
    rows = [
        _row("m1", "c1", "1/A", 5.0),
        _row("m1", "c1", "113/B", 5.0),
        _row("m2", "c2", "1/A", 4.0),
        _row("m2", "c2", "113/B", 4.0),
        _row("m3", "c2", "1/A", 3.0),
        _row("m3", "c2", "113/B", 3.0),
    ]
    verdicts = [
        _verdict(rows[0], True),
        _verdict(rows[1], False),  # m1 c1: 0.5 on n=2, 1.0 when excluding 113/B
        _verdict(rows[2], True),
        _verdict(rows[3], True),   # m2 c2: 1.0
        _verdict(rows[4], True),
        _verdict(rows[5], True),   # m3 c2: 1.0 but fails X5
    ]
    gates = {
        ("m1", "c1", 42): Gate(2, 2, 0.0, 0.0, 0.0, True),
        ("m2", "c2", 42): Gate(2, 2, 0.0, 0.0, 0.0, True),
        ("m3", "c2", 42): Gate(2, 2, 0.0, 0.5, 0.0, False),
    }
    full = build_sweep_report(rows, verdicts, gates, resamples=1000, seed=42)
    top5 = full["top5"]
    assert isinstance(top5, list) and len(top5) == 2
    assert top5[0]["model_id"] == "m2"
    assert top5[1]["model_id"] == "m1"
    assert top5[1]["hoverall"] == pytest.approx(0.5)

    sens = build_sweep_report(
        rows, verdicts, gates, exclude_problems={"113/B"}, resamples=1000, seed=42
    )
    assert sens["excluded_problems"] == ["113/B"]
    sens_table = sens["table"]
    assert isinstance(sens_table, list)
    sens_m1 = next(e for e in sens_table if e["model_id"] == "m1")
    assert sens_m1["hoverall"] == pytest.approx(1.0)


def test_g233_ranking_policy_lock_and_sha256() -> None:
    path = Path("configs/m2-sweep/g233-ranking-policy.yaml")
    policy = load_ranking_policy(path)
    assert policy.decision_id == "G2.33"
    assert policy.approved_at == "2026-11-26T19:40:00+07:00"
    assert policy.primary_n == 36
    assert policy.canonical_excluded() == {"113/B", "225/C", "364/E", "419/A"}
    assert policy.excluded_problems_sha256 == excluded_list_sha256(policy.excluded_problems)
    assert policy.pre_lock_hoverall_viewed is False
    assert policy.judge_selection is not None
    assert policy.judge_selection.primary_judge.name == "120b-low"
    assert policy.judge_selection.sensitivity_judge.name == "20b-low"
    assert policy.judge_selection.effective_before_ranking_viewed is True
    assert set(policy.sensitivity_sets) == {"n40_full", "n34_no_fstat"}
    assert policy.sensitivity_sets["n40_full"].canonical_set() == set()
    assert policy.sensitivity_sets["n34_no_fstat"].canonical_set() == {
        "113/B",
        "225/C",
        "364/E",
        "419/A",
        "707/D",
        "888/G",
    }

    raw = yaml.safe_load(path.read_bytes())
    raw["excluded_problems"] = ["113/B", "225/C", "364/E", "999/Z"]
    with pytest.raises(ValidationError, match="excluded_problems_sha256 mismatch"):
        RankingPolicy.model_validate(raw, strict=True)


def test_g256_feasibility_policy_lock_and_strict() -> None:
    path = Path("configs/m2-sweep/g256-feasibility.yaml")
    policy = load_feasibility_policy(path)
    assert policy.decision_id == "G2.56"
    assert policy.effective_before_eval_numbers is True
    assert policy.primary_model_id == "aisingapore/Qwen-SEA-LION-v4.5-27B-IT"
    assert policy.fallback_model_id == "google/gemma-4-E4B-it"
    assert policy.smoke_checks.max_vram_reserved_gib == 46.0
    assert policy.schedule_gate.eval_hours == 3.0
    assert policy.schedule_gate.finish_before == "2026-11-29T01:30:00+07:00"

    raw = yaml.safe_load(path.read_bytes())
    raw["unexpected_key"] = True
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        FeasibilityPolicy.model_validate(raw, strict=True)


def test_g262_human_eval_policy_lock_and_strict() -> None:
    path = Path("configs/m2-sweep/g262-human-eval.yaml")
    policy = load_human_eval_policy(path)
    assert policy.decision_id == "G2.62"
    assert policy.effective_before_eval_numbers is True
    assert policy.dataset.name == "eval-hint-v1.1-crlf"
    assert policy.dataset.n_problems == 36
    assert policy.primary_metric.hau_hints == 72
    assert policy.primary_metric.khoi_hints == 40
    assert policy.primary_metric.khoi_problems == 20
    assert policy.bootstrap.resamples == 10000
    assert policy.bootstrap.seed == 42
    assert policy.secondary_metric.judge_name == "120b-low"

    raw = yaml.safe_load(path.read_bytes())
    raw["extra_field"] = 123
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        HumanEvalPolicy.model_validate(raw, strict=True)
    raw.pop("extra_field")
    raw["recorded_at"] = "2026-11-27T00:05:00"
    with pytest.raises(ValidationError, match="timezone offset"):
        HumanEvalPolicy.model_validate(raw, strict=True)


def test_g263_serving_parity_policy_lock_and_strict() -> None:
    path = Path("configs/m2-sweep/g263-serving-parity.yaml")
    policy = load_serving_parity_policy(path)
    assert policy.decision_id == "G2.63"
    assert policy.effective_before_eval_numbers is True
    assert policy.require_same_stack_and_precision is True
    assert policy.forbid_merge_and_requantize is True
    assert policy.fp8_lora_serving_plan.ft_adapter_mode == "unmerged_runtime_lora"
    assert policy.g219_top2_policy.locked_top2_model_id == "google/gemma-4-E4B-it"
    assert policy.g219_top2_policy.locked_top2_condition == "c2"
    assert policy.g219_top2_policy.g260_sensitivity_only is True
    assert policy.g264_arm_definitions.decision_id == "G2.64"
    assert policy.g264_arm_definitions.per_rule == "G2.3"
    assert policy.g264_arm_definitions.c_base == "c1"
    assert policy.g264_arm_definitions.c_test == "c2"
    assert policy.g264_arm_definitions.c_ft == "c2_plus_adapter"
    assert policy.g264_arm_definitions.blind_human_eval_base_arm == "C-test"
    assert policy.g264_arm_definitions.c_base_usage == "automatic_metrics_only"

    raw = yaml.safe_load(path.read_bytes())
    raw["unknown_key"] = "nope"
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ServingParityPolicy.model_validate(raw, strict=True)
    raw.pop("unknown_key")
    raw["recorded_at"] = "2026-11-27T14:55:00"
    with pytest.raises(ValidationError, match="timezone offset"):
        ServingParityPolicy.model_validate(raw, strict=True)


def test_g265_invalid_handling_policy_lock_and_strict() -> None:
    path = Path("configs/m2-sweep/g265-invalid-handling.yaml")
    policy = load_invalid_handling_policy(path)
    assert policy.decision_id == "G2.65"
    assert policy.effective_before_ft_quality_or_judge_numbers is True
    assert policy.condition_definitions.per_rule == "G2.3"
    assert policy.condition_definitions.blind_eval_base_arm == "C-test"
    assert policy.condition_definitions.c_base.sweep_condition == "c1"
    assert policy.condition_definitions.c_test.sweep_condition == "c2"
    assert policy.condition_definitions.c_ft.adapter == "unmerged_runtime_lora"
    assert policy.invalid_handling.auto_score_hoverall is False
    assert policy.invalid_handling.primary_denominator_per_arm == 36
    assert policy.invalid_handling.exclude_from_annotator_packets is True
    assert policy.invalid_handling.sensitivity_analysis == "paired_valid_only"
    assert policy.c_ft_parity.max_model_len == 8192
    assert policy.c_ft_parity.seed == 42

    raw = yaml.safe_load(path.read_bytes())
    raw["unexpected_field"] = True
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        InvalidHandlingPolicy.model_validate(raw, strict=True)
    raw.pop("unexpected_field")
    raw["recorded_at"] = "2026-11-28T19:28:00"
    with pytest.raises(ValidationError, match="timezone offset"):
        InvalidHandlingPolicy.model_validate(raw, strict=True)



def test_g266_rerun_policy_lock_and_strict() -> None:
    path = Path("configs/m2-sweep/g266-rerun-single-process.yaml")
    policy = load_rerun_policy(path)
    assert policy.decision_id == "G2.66"
    assert policy.rerun_effective_before_outputs is True
    assert policy.single_process.same_vllm_process is True
    assert policy.single_process.conditions_in_order == ["C-test", "C-base", "C-ft"]
    assert policy.official_run.run0_role == "reproducibility_note_only"
    assert policy.g265_rules_retained.denominator_per_arm == 36

    raw = yaml.safe_load(path.read_bytes())
    raw["extra_field"] = 1
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        RerunSingleProcessPolicy.model_validate(raw, strict=True)
    raw.pop("extra_field")
    raw["recorded_at"] = "2026-11-28T19:55:00"
    with pytest.raises(ValidationError, match="timezone offset"):
        RerunSingleProcessPolicy.model_validate(raw, strict=True)
