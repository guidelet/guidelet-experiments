"""Sweep reporting: HOverall table by model x config, Top 5, X5 summary, and B9 bootstrap CI."""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from random import Random
from statistics import median

from gx.hintdata.judge.models import Verdict

from .finetune_gate import quantile
from .grading import Gate, judge_id
from .plan import ConditionName
from .runner import Result

B9_RESAMPLES = 10000
B9_CONFIDENCE = 0.95
B9_SEED = 42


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
    excluded = exclude_problems or set()
    known: dict[str, Verdict] = {}
    for verdict in verdicts:
        if verdict.item_id in known:
            raise ValueError(f"Duplicate verdict key: {verdict.item_id}")
        known[verdict.item_id] = verdict

    grouped: dict[tuple[str, ConditionName, int], list[Result]] = defaultdict(list)
    for row in rows:
        if row.problem_id in excluded:
            continue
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
    return {
        "excluded_problems": sorted(excluded),
        "bootstrap": {"resamples": resamples, "confidence": confidence, "seed": seed, "unit": "problem_id"},
        "table": table,
        "top5": ranked_candidates[:5],
        "x5_by_model": dict(x5_by_model),
    }
