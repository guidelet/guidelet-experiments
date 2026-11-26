from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from gx.hintdata.judge.models import Verdict
from gx.m2_sweep.grading import Gate, judge_id
from gx.m2_sweep.plan import ConditionName
from gx.m2_sweep.reporting import (
    RankingPolicy,
    bootstrap_overall_ci,
    build_sweep_report,
    excluded_list_sha256,
    load_ranking_policy,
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
