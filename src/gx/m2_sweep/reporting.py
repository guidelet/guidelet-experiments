"""Sweep reporting: G2.33 locked n=36 policy, HOverall by model x config, Top 5, X5, and B9 CI."""

import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from random import Random
from statistics import median
from typing import Literal, Self

import yaml
from pydantic import Field, PositiveFloat, PositiveInt, model_validator

from gx.hintdata.judge.models import Verdict
from gx.hintdata.sampling.ids import codeforces_id
from gx.hintdata.sft.rules import HintFilter
from gx.validation import StrictModel

from .finetune_gate import GpuWindow, quantile
from .grading import Gate, judge_id, prefilter
from .plan import ConditionName, Gates
from .ranking import best_condition, grouped_scores
from .runner import Example, Result

B9_RESAMPLES = 10000
B9_CONFIDENCE = 0.95
B9_SEED = 42


def excluded_list_sha256(problems: Iterable[str]) -> str:
    """Canonical SHA-256 over the sorted compact JSON list of canonical problem IDs."""
    canonical = sorted(codeforces_id(p) for p in problems)
    payload = json.dumps(canonical, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class SensitivitySet(StrictModel):
    excluded_problems: list[str]
    reason: str = Field(min_length=1)

    def canonical_set(self) -> set[str]:
        return {codeforces_id(p) for p in self.excluded_problems}


class SelectedJudge(StrictModel):
    name: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    reasoning_effort: str = Field(min_length=1)
    config: str = Field(min_length=1)


class JudgeSelectionPolicy(StrictModel):
    decision_id: str = Field(min_length=1)
    recorded_at: str = Field(min_length=1)
    approved_by: str = Field(min_length=1)
    effective_before_ranking_viewed: bool
    primary_judge: SelectedJudge
    sensitivity_judge: SelectedJudge
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def verify_timestamp(self) -> Self:
        ts = datetime.fromisoformat(self.recorded_at)
        if ts.utcoffset() is None:
            raise ValueError("judge_selection.recorded_at must include timezone offset")
        return self


class RankingPolicy(StrictModel):
    decision_id: str = Field(min_length=1)
    approved_at: str = Field(min_length=1)
    approved_by: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    primary_n: PositiveInt
    excluded_problems: list[str]
    excluded_problems_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    pre_lock_hoverall_viewed: bool
    judge_selection: JudgeSelectionPolicy | None = None
    sensitivity_sets: dict[str, SensitivitySet] = Field(default_factory=dict)

    @model_validator(mode="after")
    def verify_lock(self) -> Self:
        ts = datetime.fromisoformat(self.approved_at)
        if ts.utcoffset() is None:
            raise ValueError("Ranking policy approved_at must include timezone offset")
        canonical = [codeforces_id(p) for p in self.excluded_problems]
        if len(canonical) != len(set(canonical)):
            raise ValueError("Duplicate problem IDs in excluded_problems")
        if self.primary_n + len(canonical) != 40:
            raise ValueError("primary_n + len(excluded_problems) must equal 40 dev problems")
        actual_sha = excluded_list_sha256(canonical)
        if actual_sha != self.excluded_problems_sha256:
            raise ValueError(
                f"excluded_problems_sha256 mismatch: expected {actual_sha}, got {self.excluded_problems_sha256}"
            )
        return self

    def canonical_excluded(self) -> set[str]:
        return {codeforces_id(p) for p in self.excluded_problems}


def load_ranking_policy(path: Path) -> RankingPolicy:
    return RankingPolicy.model_validate(yaml.safe_load(path.read_bytes()), strict=True)


def _require_tz(value: str, label: str) -> datetime:
    ts = datetime.fromisoformat(value)
    if ts.utcoffset() is None:
        raise ValueError(f"{label} must include timezone offset")
    return ts


class FeasibilitySmokeChecks(StrictModel):
    require_measured_tok_per_sec: Literal[True]
    max_vram_reserved_gib: PositiveFloat
    require_resume_ok: Literal[True]
    require_finite_loss: Literal[True]


class FeasibilityScheduleGate(StrictModel):
    epochs: PositiveInt
    eval_hours: PositiveFloat
    finish_before: str = Field(min_length=1)
    gpu_window: GpuWindow
    on_exceed_action: Literal["switch_to_fallback_and_record_limitation"]

    @model_validator(mode="after")
    def verify_finish_before(self) -> Self:
        _require_tz(self.finish_before, "schedule_gate.finish_before")
        return self


class FeasibilityPolicy(StrictModel):
    decision_id: Literal["G2.56"]
    recorded_at: str = Field(min_length=1)
    approved_by: str = Field(min_length=1)
    effective_before_eval_numbers: Literal[True]
    primary_model_id: str = Field(min_length=1)
    primary_condition: ConditionName
    fallback_model_id: str = Field(min_length=1)
    fallback_condition: ConditionName
    smoke_checks: FeasibilitySmokeChecks
    schedule_gate: FeasibilityScheduleGate
    requires_hau_train_approval: Literal[True]
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def verify_recorded_at(self) -> Self:
        _require_tz(self.recorded_at, "recorded_at")
        return self


class HumanEvalDataset(StrictModel):
    name: str = Field(min_length=1)
    n_problems: PositiveInt
    hint_level: Literal["L2"]


class HumanEvalPrimaryMetric(StrictModel):
    name: Literal["human_hoverall"]
    blind: Literal[True]
    shuffle_seed: int
    hide_source: Literal[True]
    primary_annotator: str = Field(min_length=1)
    hau_hints: PositiveInt
    khoi_hints: PositiveInt
    khoi_problems: PositiveInt
    khoi_sample_seed: int
    khoi_include_both_pair: Literal[True]

    @model_validator(mode="after")
    def verify_pair_counts(self) -> Self:
        if self.khoi_hints != 2 * self.khoi_problems:
            raise ValueError("khoi_hints must equal 2 * khoi_problems")
        return self


class HumanEvalBootstrap(StrictModel):
    method: Literal["B9"]
    resamples: Literal[10000]
    confidence: float
    seed: int
    unit: Literal["problem_id"]
    paired: Literal[True]

    @model_validator(mode="after")
    def verify_confidence(self) -> Self:
        if self.confidence != 0.95:
            raise ValueError("G2.62 requires 95% confidence interval")
        return self


class HumanEvalAcceptanceRule(StrictModel):
    policy_id: Literal["G2.19"]
    computed_on: Literal["human_hoverall"]
    primary_annotator: str = Field(min_length=1)


class HumanEvalSecondaryMetric(StrictModel):
    judge_name: str = Field(min_length=1)
    include_calibration_metrics: list[Literal["tpr", "tnr", "always_true_baseline"]]

    @model_validator(mode="after")
    def verify_metrics(self) -> Self:
        if set(self.include_calibration_metrics) != {"tpr", "tnr", "always_true_baseline"}:
            raise ValueError("secondary_metric must include tpr, tnr, and always_true_baseline")
        return self


class HumanEvalFallback(StrictModel):
    deadline: str = Field(min_length=1)
    use_metric: str = Field(min_length=1)
    record_limitation: Literal[True]

    @model_validator(mode="after")
    def verify_deadline(self) -> Self:
        _require_tz(self.deadline, "fallback_if_human_unavailable.deadline")
        return self


class HumanEvalPolicy(StrictModel):
    decision_id: Literal["G2.62"]
    recorded_at: str = Field(min_length=1)
    approved_by: str = Field(min_length=1)
    effective_before_eval_numbers: Literal[True]
    dataset: HumanEvalDataset
    primary_metric: HumanEvalPrimaryMetric
    bootstrap: HumanEvalBootstrap
    acceptance_rule: HumanEvalAcceptanceRule
    secondary_metric: HumanEvalSecondaryMetric
    fallback_if_human_unavailable: HumanEvalFallback
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def verify_policy(self) -> Self:
        _require_tz(self.recorded_at, "recorded_at")
        if self.primary_metric.hau_hints != 2 * self.dataset.n_problems:
            raise ValueError("primary_metric.hau_hints must equal 2 * dataset.n_problems")
        if self.primary_metric.khoi_problems > self.dataset.n_problems:
            raise ValueError("khoi_problems cannot exceed dataset.n_problems")
        return self


def load_feasibility_policy(path: Path) -> FeasibilityPolicy:
    return FeasibilityPolicy.model_validate(yaml.safe_load(path.read_bytes()), strict=True)


def load_human_eval_policy(path: Path) -> HumanEvalPolicy:
    return HumanEvalPolicy.model_validate(yaml.safe_load(path.read_bytes()), strict=True)


class Fp8LoraServingPlan(StrictModel):
    primary_stack: Literal["vllm_fp8_dynamic_unmerged_lora"]
    base_conditions: list[Literal["C-base", "C-test"]]
    ft_condition: Literal["C-ft"]
    ft_adapter_mode: Literal["unmerged_runtime_lora"]
    verify_before_eval: Literal[True]
    max_verify_minutes: PositiveInt


class ServingParityFallback(StrictModel):
    action: Literal["rerun_base_and_test_on_ft_stack_discard_fp8_and_record_reason"]
    stop_and_ask_hau_before_train: Literal[True]


class G219Top2Policy(StrictModel):
    locked_top2_model_id: str = Field(min_length=1)
    locked_top2_condition: ConditionName
    g260_sensitivity_model_id: str = Field(min_length=1)
    g260_sensitivity_only: Literal[True]


class G264ArmDefinitions(StrictModel):
    decision_id: Literal["G2.64"]
    per_rule: Literal["G2.3"]
    amended_at: str = Field(min_length=1)
    c_base: Literal["c1"]
    c_test: Literal["c2"]
    c_ft: Literal["c2_plus_adapter"]
    blind_human_eval_base_arm: Literal["C-test"]
    c_base_usage: Literal["automatic_metrics_only"]
    prior_c2_output_relabeling: str = Field(min_length=1)

    @model_validator(mode="after")
    def verify_amended_at(self) -> Self:
        _require_tz(self.amended_at, "g264_arm_definitions.amended_at")
        return self


class ServingParityPolicy(StrictModel):
    decision_id: Literal["G2.63"]
    recorded_at: str = Field(min_length=1)
    approved_by: str = Field(min_length=1)
    effective_before_eval_numbers: Literal[True]
    require_same_stack_and_precision: Literal[True]
    fp8_lora_serving_plan: Fp8LoraServingPlan
    fallback_if_fp8_lora_fails: ServingParityFallback
    forbid_merge_and_requantize: Literal[True]
    g219_top2_policy: G219Top2Policy
    g264_arm_definitions: G264ArmDefinitions
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def verify_recorded_at(self) -> Self:
        _require_tz(self.recorded_at, "recorded_at")
        return self


def load_serving_parity_policy(path: Path) -> ServingParityPolicy:
    return ServingParityPolicy.model_validate(yaml.safe_load(path.read_bytes()), strict=True)


class G265ArmSpec(StrictModel):
    sweep_condition: Literal["c1", "c2"]
    include_failing_test: bool
    temperature: float
    adapter: Literal["none", "unmerged_runtime_lora"]
    usage: Literal["automatic_metrics_only", "blind_eval_base_arm", "blind_eval_ft_arm"]


class G265ConditionDefinitions(StrictModel):
    per_rule: Literal["G2.3"]
    c_base: G265ArmSpec
    c_test: G265ArmSpec
    c_ft: G265ArmSpec
    blind_eval_base_arm: Literal["C-test"]

    @model_validator(mode="after")
    def verify_g23_mapping(self) -> Self:
        if (
            self.c_base.sweep_condition != "c1"
            or self.c_base.include_failing_test is not False
            or self.c_base.temperature != 0.2
            or self.c_base.adapter != "none"
        ):
            raise ValueError("C-base must match G2.3 c1 (no failing test, T=0.2, no adapter)")
        if (
            self.c_test.sweep_condition != "c2"
            or self.c_test.include_failing_test is not True
            or self.c_test.temperature != 0.2
            or self.c_test.adapter != "none"
        ):
            raise ValueError("C-test must match G2.3 c2 (with failing test, T=0.2, no adapter)")
        if (
            self.c_ft.sweep_condition != "c2"
            or self.c_ft.include_failing_test is not True
            or self.c_ft.temperature != 0.2
            or self.c_ft.adapter != "unmerged_runtime_lora"
        ):
            raise ValueError("C-ft must match G2.3 c2 + unmerged_runtime_lora")
        return self


class G265InvalidHandlingRule(StrictModel):
    invalid_statuses: list[str] = Field(min_length=1)
    auto_score_hoverall: Literal[False]
    primary_denominator_per_arm: PositiveInt
    exclude_from_annotator_packets: Literal[True]
    record_separate_invalid_counts: Literal[True]
    sensitivity_analysis: Literal["paired_valid_only"]
    khoi_stratification_rule: Literal["O-16.2"]
    khoi_target_per_arm: PositiveInt


class G265CFtParity(StrictModel):
    max_model_len: Literal[8192]
    seed: Literal[42]
    same_generation_params_and_prompt_as_c_test: Literal[True]


class InvalidHandlingPolicy(StrictModel):
    decision_id: Literal["G2.65"]
    recorded_at: str = Field(min_length=1)
    approved_by: str = Field(min_length=1)
    effective_before_ft_outputs: bool
    effective_before_ft_quality_or_judge_numbers: Literal[True]
    timing_disclosure: str = Field(min_length=1)
    condition_definitions: G265ConditionDefinitions
    invalid_handling: G265InvalidHandlingRule
    c_ft_parity: G265CFtParity
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def verify_recorded_at(self) -> Self:
        _require_tz(self.recorded_at, "recorded_at")
        return self


def load_invalid_handling_policy(path: Path) -> InvalidHandlingPolicy:
    return InvalidHandlingPolicy.model_validate(yaml.safe_load(path.read_bytes()), strict=True)


class G266ArmSpec(StrictModel):
    sweep_condition: Literal["c1", "c2"]
    adapter: Literal["none", "unmerged_final_adapter"]


class G266SingleProcess(StrictModel):
    conditions_in_order: list[Literal["C-test", "C-base", "C-ft"]]
    c_base: G266ArmSpec
    c_test: G266ArmSpec
    c_ft: G266ArmSpec
    same_vllm_process: Literal[True]
    vllm_flags: list[str] = Field(min_length=1)
    fp8_model_id: str = Field(min_length=1)
    fp8_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    seed: Literal[42]
    temperature: float
    adapter_safetensors_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    output_dir: str = Field(min_length=1)

    @model_validator(mode="after")
    def verify_arms(self) -> Self:
        if sorted(self.conditions_in_order) != ["C-base", "C-ft", "C-test"]:
            raise ValueError("All three conditions must run exactly once")
        if (self.c_base.sweep_condition, self.c_base.adapter) != ("c1", "none"):
            raise ValueError("C-base must be c1 without adapter")
        if (self.c_test.sweep_condition, self.c_test.adapter) != ("c2", "none"):
            raise ValueError("C-test must be c2 without adapter")
        if (self.c_ft.sweep_condition, self.c_ft.adapter) != ("c2", "unmerged_final_adapter"):
            raise ValueError("C-ft must be c2 with unmerged adapter")
        if self.temperature != 0.2:
            raise ValueError("temperature must be 0.2")
        return self


class G266OfficialRun(StrictModel):
    rerun_is_official_regardless_of_result: Literal[True]
    run0_role: Literal["reproducibility_note_only"]
    run0_dirs: list[str] = Field(min_length=1)
    superseded_packets: list[str] = Field(min_length=1)


class G266G265Rules(StrictModel):
    invalid_hint_hoverall_false: Literal[True]
    denominator_per_arm: Literal[36]
    exclude_invalid_from_annotator_packets: Literal[True]
    sensitivity_paired_valid: Literal[True]


class RerunSingleProcessPolicy(StrictModel):
    decision_id: Literal["G2.66"]
    recorded_at: str = Field(min_length=1)
    approved_by: str = Field(min_length=1)
    rerun_effective_before_outputs: Literal[True]
    single_process: G266SingleProcess
    official_run: G266OfficialRun
    g265_rules_retained: G266G265Rules
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def verify_recorded_at(self) -> Self:
        _require_tz(self.recorded_at, "recorded_at")
        return self


def load_rerun_policy(path: Path) -> RerunSingleProcessPolicy:
    return RerunSingleProcessPolicy.model_validate(yaml.safe_load(path.read_bytes()), strict=True)


@dataclass(frozen=True)
class BootstrapCI:
    point: float
    lower: float
    upper: float
    items: int
    problems: int
    resamples: int
    seed: int
    confidence: float


def bootstrap_overall_ci(
    pairs: Sequence[tuple[str, bool]],
    *,
    resamples: int = B9_RESAMPLES,
    confidence: float = B9_CONFIDENCE,
    seed: int = B9_SEED,
) -> BootstrapCI:
    """Cluster bootstrap over problem_id (B9: 10,000 resamples, seed 42, 95% CI)."""
    if not pairs:
        raise ValueError("Bootstrap requires at least one graded item")
    groups: dict[str, tuple[int, int]] = {}
    hits = 0
    for problem_id, overall in pairs:
        hits += int(overall)
        ok_cnt, total_cnt = groups.get(problem_id, (0, 0))
        groups[problem_id] = (ok_cnt + int(overall), total_cnt + 1)
    units = [groups[key] for key in sorted(groups)]
    rng = Random(seed)
    draws = []
    for _ in range(resamples):
        sample = rng.choices(units, k=len(units))
        draws.append(sum(ok for ok, _ in sample) / sum(n for _, n in sample))
    draws.sort()
    alpha = (1.0 - confidence) / 2
    return BootstrapCI(
        point=hits / len(pairs),
        lower=quantile(draws, alpha),
        upper=quantile(draws, 1.0 - alpha),
        items=len(pairs),
        problems=len(units),
        resamples=resamples,
        seed=seed,
        confidence=confidence,
    )


def build_sweep_report(
    rows: Iterable[Result],
    verdicts: Iterable[Verdict],
    gates: dict[tuple[str, str, int], Gate],
    *,
    exclude_problems: set[str] | None = None,
    resamples: int = B9_RESAMPLES,
    confidence: float = B9_CONFIDENCE,
    seed: int = B9_SEED,
) -> dict[str, object]:
    """Produce HOverall by model x config, Top 5, X5 by model, and B9 bootstrap CIs."""
    excluded = {codeforces_id(p) for p in (exclude_problems or set())}
    verdict_list = list(verdicts)
    known: dict[str, Verdict] = {}
    for verdict in verdict_list:
        if verdict.item_id in known:
            raise ValueError(f"Duplicate verdict key: {verdict.item_id}")
        known[verdict.item_id] = verdict

    filtered_rows = [row for row in rows if row.problem_id not in excluded]
    grouped: dict[tuple[str, ConditionName, int], list[Result]] = defaultdict(list)
    for row in filtered_rows:
        grouped[row.model_id, row.condition, row.seed].append(row)

    table: list[dict[str, object]] = []
    x5_by_model: dict[str, dict[str, dict[str, object]]] = defaultdict(dict)
    for key in sorted(grouped):
        model_id, condition, run_seed = key
        group = grouped[key]
        gate = gates[key]
        x5_payload = asdict(gate)
        x5_by_model[model_id][condition] = x5_payload

        eligible = [row for row in group if row.status == "ok" and row.hint]
        lats = [row.latency_seconds for row in eligible]
        p50 = median(lats) if lats else None
        outcomes = [known.get(judge_id(row)) for row in eligible]
        complete_verdicts = [
            (row.problem_id, verdict)
            for row, verdict in zip(eligible, outcomes, strict=True)
            if verdict is not None and verdict.status == "ok" and verdict.overall is not None
        ]
        all_graded = bool(eligible) and len(complete_verdicts) == len(eligible)
        ci_payload: dict[str, object] | None = None
        attrs: dict[str, float] | None = None
        if all_graded:
            ci = bootstrap_overall_ci(
                [(pid, bool(v.overall)) for pid, v in complete_verdicts],
                resamples=resamples,
                confidence=confidence,
                seed=seed,
            )
            ci_payload = asdict(ci)
            attrs = {
                name: sum(getattr(v, name) is True for _, v in complete_verdicts)
                / len(complete_verdicts)
                for name in ("correct", "informative", "conceal", "comprehensible", "overall")
            }

        table.append(
            {
                "model_id": model_id,
                "condition": condition,
                "seed": run_seed,
                "x5": x5_payload,
                "latency_p50_seconds": p50,
                "graded_items": len(complete_verdicts),
                "grading_complete": all_graded,
                "hoverall": ci_payload["point"] if ci_payload else None,
                "b9_ci": ci_payload,
                "attributes": attrs,
            }
        )

    ranked_candidates = [
        entry
        for entry in table
        if bool(entry["x5"]["passes"])  # type: ignore[index]
        and entry["hoverall"] is not None
        and entry["latency_p50_seconds"] is not None
    ]
    ranked_candidates.sort(
        key=lambda e: (
            -float(e["hoverall"]),  # type: ignore[arg-type]
            float(e["latency_p50_seconds"]),  # type: ignore[arg-type]
            str(e["model_id"]),
            str(e["condition"]),
        )
    )
    selected_cond: ConditionName | None = None
    if verdict_list:
        try:
            selected_cond = best_condition(grouped_scores(filtered_rows, verdict_list, gates))
        except ValueError:
            selected_cond = None
    top1 = (
        f"{ranked_candidates[0]['model_id']}::{ranked_candidates[0]['condition']}"
        if ranked_candidates
        else None
    )
    entering_ranking = [
        f"{entry['model_id']}::{entry['condition']}"
        for entry in table
        if bool(entry["x5"]["passes"])  # type: ignore[index]
    ]
    return {
        "excluded_problems": sorted(excluded),
        "excluded_problems_sha256": excluded_list_sha256(excluded),
        "n_problems": 40 - len(excluded),
        "bootstrap": {
            "resamples": resamples,
            "confidence": confidence,
            "seed": seed,
            "unit": "problem_id",
        },
        "best_condition": selected_cond,
        "top1": top1,
        "entering_ranking": entering_ranking,
        "table": table,
        "top5": ranked_candidates[:5],
        "x5_by_model": dict(x5_by_model),
    }


def _x5_diffs(
    base_report: dict[str, object], target_report: dict[str, object]
) -> list[dict[str, object]]:
    base_x5 = base_report["x5_by_model"]
    target_x5 = target_report["x5_by_model"]
    assert isinstance(base_x5, dict) and isinstance(target_x5, dict)
    changes: list[dict[str, object]] = []
    for model_id in sorted(base_x5):
        for cond in sorted(base_x5[model_id]):
            g_base = base_x5[model_id][cond]
            g_tgt = target_x5.get(model_id, {}).get(cond)
            if g_tgt and g_base["passes"] != g_tgt["passes"]:
                changes.append(
                    {
                        "model_id": model_id,
                        "condition": cond,
                        "from_passes": g_base["passes"],
                        "to_passes": g_tgt["passes"],
                        "from_non_vi": g_base["non_vietnamese_rate"],
                        "to_non_vi": g_tgt["non_vietnamese_rate"],
                        "from_invalid": g_base["invalid_rate"],
                        "to_invalid": g_tgt["invalid_rate"],
                    }
                )
    return changes


def build_policy_report(
    rows: Sequence[Result],
    verdicts: Sequence[Verdict],
    inputs: dict[str, Example],
    rule: HintFilter,
    gates_cfg: Gates,
    policy: RankingPolicy,
    *,
    resamples: int = B9_RESAMPLES,
    confidence: float = B9_CONFIDENCE,
    seed: int = B9_SEED,
) -> dict[str, object]:
    """Run primary G2.33 report (n=36) plus locked sensitivity sets (n=40, n=34)."""

    def _run_for(excluded: set[str]) -> dict[str, object]:
        filtered = [row for row in rows if row.problem_id not in excluded]
        gate_report = prefilter(filtered, inputs, rule, gates_cfg)
        return build_sweep_report(
            rows,
            verdicts,
            gate_report,
            exclude_problems=excluded,
            resamples=resamples,
            confidence=confidence,
            seed=seed,
        )

    primary = _run_for(policy.canonical_excluded())
    sensitivity = {
        name: _run_for(spec.canonical_set()) for name, spec in policy.sensitivity_sets.items()
    }
    all_sets = {"primary": primary, **sensitivity}
    best_by_set = {name: rep["best_condition"] for name, rep in all_sets.items()}
    top1_by_set = {name: rep["top1"] for name, rep in all_sets.items()}
    non_null_best = {v for v in best_by_set.values() if v is not None}
    non_null_top1 = {v for v in top1_by_set.values() if v is not None}

    n40 = sensitivity.get("n40_full")
    n34 = sensitivity.get("n34_no_fstat")
    return {
        "policy": policy.model_dump(mode="json"),
        "primary": primary,
        "sensitivity": sensitivity,
        "comparison": {
            "best_condition_by_set": best_by_set,
            "top1_by_set": top1_by_set,
            "best_condition_changed": len(non_null_best) > 1 if non_null_best else None,
            "top1_changed": len(non_null_top1) > 1 if non_null_top1 else None,
            "entering_ranking_primary_n36": primary["entering_ranking"],
            "x5_changes_n40_to_n36": _x5_diffs(n40, primary) if n40 else [],
            "x5_changes_n36_to_n34": _x5_diffs(primary, n34) if n34 else [],
        },
    }
