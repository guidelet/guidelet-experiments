"""Aggregate attribution, faithfulness, and independently reviewed plausibility."""

from collections.abc import Mapping, Sequence
from dataclasses import asdict
from statistics import mean

from .config import BugLabel, Item, RunConfig
from .lifecycle import GroupRow, Outcome
from .metrics import LineHits, PlausibilityEvaluator, bootstrap, wilson


def _paired(rows: Sequence[GroupRow], config: RunConfig) -> dict[str, object]:
    pairs = (
        ("group_occlusion", "random"),
        ("grad_x_input", "random"),
        ("group_occlusion", "grad_x_input"),
    )
    return (
        {
            f"{left}_minus_{right}": bootstrap(
                [
                    row.scores.curves[left].comprehensiveness[1]
                    - row.scores.curves[right].comprehensiveness[1]
                    for row in rows
                    if row.scores is not None
                ],
                config.bootstrap_repeats,
                config.seed,
            )
            for left, right in pairs
        }
        if rows
        else {}
    )


def group_summary(rows: Sequence[GroupRow], config: RunConfig) -> list[dict[str, object]]:
    """Produce signed means and paired-item bootstrap intervals by method and group."""
    summary: list[dict[str, object]] = []
    for method in ("group_occlusion", "grad_x_input"):
        for group in config.groups:
            scores = [row.methods[method][group] for row in rows if row.methods is not None]
            if scores:
                center, low, high = bootstrap(
                    [score.total for score in scores], config.bootstrap_repeats, config.seed
                )
                summary.append(
                    {
                        "method": method,
                        "group": group,
                        "n": len(scores),
                        "mean": center,
                        "low95": low,
                        "high95": high,
                        "positive_mean": mean(score.positive for score in scores),
                        "negative_mean": mean(score.negative for score in scores),
                        "mean_per_token": mean(score.mean_per_token for score in scores),
                    }
                )
    return summary


def _plausibility(
    outcome: Outcome,
    labels: Mapping[str, BugLabel],
    method: str,
) -> dict[str, object]:
    evaluator = PlausibilityEvaluator()
    hits: list[LineHits] = []
    counts = {"missing": 0, "unlocatable": 0, "unavailable": 0}
    rankings = {
        row.item_id: sorted(
            row.gradient_lines or {},
            key=lambda line: (-(row.gradient_lines or {})[line].total, line),
        )
        for row in outcome.groups
    }
    if method == "line_occlusion":
        rankings = {
            row.item_id: sorted(row.scores, key=lambda line: (-row.scores[line].total, line))
            for row in outcome.code
            if all(len(unit) == 1 for unit in row.units)
        }
    for row in outcome.groups:
        label = labels.get(row.item_id)
        ranking = rankings.get(row.item_id)
        if label is None:
            counts["missing"] += 1
        elif label.status == "unlocatable":
            counts["unlocatable"] += 1
        elif not ranking:
            counts["unavailable"] += 1
        else:
            hits.append(evaluator.evaluate(ranking, set(label.lines)))
    if not hits:
        return {"n": 0, **counts}
    return {
        "n": len(hits),
        **counts,
        "hit1": mean(row.hit1 for row in hits),
        "hit3": mean(row.hit3 for row in hits),
        "mrr": mean(row.reciprocal_rank for row in hits),
        "hit1_wilson95": wilson(sum(row.hit1 for row in hits), len(hits)),
        "hit3_wilson95": wilson(sum(row.hit3 for row in hits), len(hits)),
        "random_hit1": mean(row.random_hit1 for row in hits),
        "random_hit3": mean(row.random_hit3 for row in hits),
        "random_mrr": mean(row.random_mrr for row in hits),
    }


def _examples(items: Mapping[str, Item], rows: Sequence[GroupRow]) -> list[dict[str, object]]:
    ordered = sorted(rows, key=lambda row: (len(items[row.item_id].sample.code), row.item_id))
    if not ordered:
        return []
    examples: list[dict[str, object]] = []
    for index in sorted({0, len(ordered) // 2, len(ordered) - 1}):
        row = ordered[index]
        sample = items[row.item_id].sample
        scores = row.gradient_lines or {}
        maximum = max((abs(score.total) for score in scores.values()), default=0)
        heatmap: list[str] = []
        for number, line in enumerate(sample.code.splitlines(), 1):
            score = scores[number].total if number in scores else 0
            intensity = round(12 * abs(score) / maximum) if maximum else 0
            bar = ("+" if score >= 0 else "-") * intensity
            heatmap.append(f"{number:>3} {score:+.5f} {bar:<12} {line}")
        examples.append(
            {
                "item_id": row.item_id,
                "hint": row.hint,
                "statement": sample.statement[:800],
                "verdict": sample.verdict_regraded,
                "failing_input": sample.failing_test.input[:300],
                "level": "L2",
                "heatmap": "\n".join(heatmap),
            }
        )
    return examples


def report(
    items: Mapping[str, Item], outcome: Outcome, labels: Mapping[str, BugLabel], config: RunConfig
) -> dict[str, object]:
    """Build the item-aligned report and preserve complete per-item metric tables."""
    valid = [row for row in outcome.groups if row.status == "ok"]
    joint = [
        row.scores.joint for row in valid if row.scores is not None and row.scores.joint is not None
    ]
    joint_summary = (
        {
            key: bootstrap(
                [float(getattr(row, key)) for row in joint], config.bootstrap_repeats, config.seed
            )
            for key in type(joint[0]).model_fields
        }
        if joint
        else {}
    )
    curves = (
        {
            name: {
                key: _average(
                    [
                        asdict(row.scores.curves[name])[key]
                        for row in valid
                        if row.scores is not None
                    ]
                )
                for key in (
                    "deletion",
                    "insertion",
                    "comprehensiveness",
                    "sufficiency",
                    "deletion_auc",
                    "insertion_auc",
                )
            }
            for name in ("group_occlusion", "grad_x_input", "random")
        }
        if valid
        else {}
    )
    return {
        "model_id": config.model.model_id,
        "revision": config.model.revision,
        "serving_mode": config.model.serving_mode,
        "prompt_version": config.prompt_version,
        "limitations": [
            "Prompt L2 không chứa trạng thái người học.",
            "Kết quả chỉ áp dụng cho hint L2 của model được nhận với chẩn đoán cố định.",
            "Nhóm diagnosis can thiệp đồng thời <target_issue> và <diagnostic_record>, giữ nhãn thẻ.",
        ],
        "paired_comprehensiveness_at_2": _paired(valid, config),
        "group_summary": group_summary(valid, config),
        "faithfulness_mean": curves,
        "code_diagnosis_deletion": joint_summary,
        "code_skipped_for_budget": bool(
            config.mode == "full" and outcome.smoke and not outcome.smoke.run_code
        ),
        "code_budget_plan": outcome.smoke.model_dump(mode="json") if outcome.smoke else None,
        "plausibility": {
            method: _plausibility(outcome, labels, method)
            for method in ("grad_x_input", "line_occlusion")
        },
        "examples": _examples(items, valid),
        "items": [row.model_dump(mode="json") for row in outcome.groups],
        "code": [row.model_dump(mode="json") for row in outcome.code],
    }


def _average(values: Sequence[object]) -> object:
    first = values[0]
    if isinstance(first, tuple):
        return tuple(
            mean(column)
            for column in zip(
                *(value for value in values if isinstance(value, tuple)),
                strict=True,
            )
        )
    return mean(value for value in values if isinstance(value, (int, float)))
