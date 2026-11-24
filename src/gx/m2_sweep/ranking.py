from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from statistics import mean, median

from gx.hintdata.judge.models import Verdict

from .grading import Gate, judge_id
from .plan import ConditionName
from .runner import Result


@dataclass(frozen=True)
class Score:
    model_id: str
    condition: ConditionName
    seed: int
    overall: float
    latencies: tuple[float, ...]


def grouped_scores(
    rows: Iterable[Result],
    verdicts: Iterable[Verdict],
    gates: dict[tuple[str, str, int], Gate],
) -> list[Score]:
    known: dict[str, Verdict] = {}
    for verdict in verdicts:
        if verdict.item_id in known:
            raise ValueError("Duplicate verdict key")
        known[verdict.item_id] = verdict
    groups: dict[tuple[str, ConditionName, int], list[Result]] = defaultdict(list)
    for row in rows:
        groups[row.model_id, row.condition, row.seed].append(row)
    scores = []
    for key, group in groups.items():
        if not gates[key].passes:
            continue
        eligible = [row for row in group if row.status == "ok" and row.hint]
        outcomes = [known.get(judge_id(row)) for row in eligible]
        if any(row is None or row.status != "ok" for row in outcomes):
            raise ValueError(f"Grading incomplete for {key}")
        scores.append(
            Score(
                *key,
                mean(row.overall is True for row in outcomes if row is not None),
                tuple(row.latency_seconds for row in eligible),
            )
        )
    return scores


def best_condition(scores: Iterable[Score]) -> ConditionName:
    groups: dict[ConditionName, list[Score]] = defaultdict(list)
    for score in scores:
        groups[score.condition].append(score)
    if not groups:
        raise ValueError("No condition passed the gates with complete grading")
    return min(
        groups,
        key=lambda name: (
            -mean(row.overall for row in groups[name]),
            median(value for row in groups[name] for value in row.latencies),
            name,
        ),
    )


def rank_models(
    scores: Iterable[Score],
    condition: ConditionName,
    seeds: set[int],
) -> list[tuple[str, float, float]]:
    groups: dict[str, list[Score]] = defaultdict(list)
    for score in scores:
        if score.condition == condition:
            groups[score.model_id].append(score)
    ranks = [
        (
            model,
            mean(row.overall for row in items),
            median(value for row in items for value in row.latencies),
        )
        for model, items in groups.items()
        if len(items) == len(seeds) and {row.seed for row in items} == seeds
    ]
    return sorted(ranks, key=lambda row: (-row[1], row[2], row[0]))
