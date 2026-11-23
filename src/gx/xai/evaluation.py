"""Evaluate placeholder rankings using independent empty-content interventions."""

from collections.abc import Mapping, Sequence
from itertools import combinations
from random import Random
from statistics import mean

from gx.validation import StrictModel

from .attribution import Attribution, AttributionInput
from .metrics import Curves, FaithfulnessEvaluator, subsets
from .prompt import Empty


class JointDeletion(StrictModel):
    """Signed drops under the individual and joint code/diagnosis deletions."""

    code: float
    diagnosis: float
    code_and_diagnosis: float
    joint_minus_code: float
    joint_minus_diagnosis: float


class GroupEvaluation(StrictModel):
    """All group scores and derived metrics for one item."""

    scores: dict[int, float]
    rankings: dict[str, tuple[str, ...]]
    curves: dict[str, Curves]
    joint: JointDeletion | None


class CodeDeletion(StrictModel):
    """Deletion score and measured number of prompt tokens removed."""

    lines: tuple[int, ...]
    drop: float
    removed_tokens: int


class CodeComparison(StrictModel):
    """Observed code deletion and its size-matched random controls."""

    observed: CodeDeletion
    random: tuple[CodeDeletion, ...]
    random_mean: float
    observed_minus_random: float


def group_evaluation(
    inputs: AttributionInput, methods: Mapping[str, Attribution]
) -> GroupEvaluation:
    """Score every retained subset, then evaluate all registered rankings."""
    names = tuple(inputs.prompt.groups)
    full_mask = (1 << len(names)) - 1
    scores = {full_mask: inputs.full}
    for retained in subsets(len(names)):
        if retained != full_mask:
            removed = [name for i, name in enumerate(names) if not (retained & (1 << i))]
            prompt = inputs.prompt.intervene(removed, Empty())
            scores[retained] = inputs.scorer.score(prompt, inputs.target)
    evaluator = FaithfulnessEvaluator(scores, len(names))
    ranks = {
        method: tuple(sorted(names, key=lambda name: (-result.groups[name].total, name)))
        for method, result in methods.items()
    }
    curves = {
        method: evaluator.ranked([names.index(name) for name in order])
        for method, order in ranks.items()
    }
    curves["random"] = evaluator.random()
    return GroupEvaluation(
        scores=scores, rankings=ranks, curves=curves, joint=joint_deletion(names, scores)
    )


def joint_deletion(names: tuple[str, ...], scores: Mapping[int, float]) -> JointDeletion | None:
    """Compare individual removals against the simultaneous empty intervention."""
    if "code" not in names or "diagnosis" not in names:
        return None
    full = (1 << len(names)) - 1
    code_bit, diagnosis_bit = (1 << names.index(name) for name in ("code", "diagnosis"))
    code = scores[full] - scores[full ^ code_bit]
    diagnosis = scores[full] - scores[full ^ diagnosis_bit]
    both = scores[full] - scores[full ^ code_bit ^ diagnosis_bit]
    return JointDeletion(
        code=code,
        diagnosis=diagnosis,
        code_and_diagnosis=both,
        joint_minus_code=both - code,
        joint_minus_diagnosis=both - diagnosis,
    )


def code_evaluation(
    inputs: AttributionInput,
    ranked: Sequence[tuple[int, ...]],
    random_sets: int,
    seed: int,
) -> dict[int, CodeComparison]:
    """Evaluate top-1 and top-3 code units with length-matched random sets."""
    full_size = len(inputs.scorer.model.encode(inputs.prompt.render()).ids)
    rng = Random(seed)
    result: dict[int, CodeComparison] = {}
    for k in (1, 3):
        if len(ranked) < k:
            continue
        selected = tuple(sorted(ranked[:k]))
        candidates = sorted(combinations(sorted(ranked), k))
        if len(candidates) > 1:
            candidates.remove(selected)
        rng.shuffle(candidates)
        ranked_candidates = [
            (_removed(inputs, candidate, full_size)[0], candidate) for candidate in candidates
        ]
        observed, _ = _removed(inputs, selected, full_size)
        ranked_candidates.sort(key=lambda row: abs(row[0] - observed))
        picks = ranked_candidates[:random_sets]
        if picks:
            picks = [picks[index % len(picks)] for index in range(random_sets)]
        observed_drop = _code_drop(inputs, selected, full_size)
        controls = tuple(_code_drop(inputs, candidate, full_size) for _, candidate in picks)
        control_mean = mean(row.drop for row in controls)
        result[k] = CodeComparison(
            observed=observed_drop,
            random=controls,
            random_mean=control_mean,
            observed_minus_random=observed_drop.drop - control_mean,
        )
    return result


def _removed(
    inputs: AttributionInput, units: Sequence[tuple[int, ...]], full_size: int
) -> tuple[int, str]:
    lines = tuple(sorted(line for unit in units for line in unit))
    prompt = inputs.prompt.hide_lines(lines, "")
    return full_size - len(inputs.scorer.model.encode(prompt).ids), prompt


def _code_drop(
    inputs: AttributionInput, units: Sequence[tuple[int, ...]], full_size: int
) -> CodeDeletion:
    removed, prompt = _removed(inputs, units, full_size)
    return CodeDeletion(
        lines=tuple(sorted(line for unit in units for line in unit)),
        drop=inputs.full - inputs.scorer.score(prompt, inputs.target),
        removed_tokens=removed,
    )
