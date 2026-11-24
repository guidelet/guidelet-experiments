import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from statistics import median

from gx.validation import StrictModel

from .job import ATTRIBUTES
from .models import Rubric, Verdict


class HumanLabel(Rubric, extra="ignore"):
    item_id: str
    rationale: str = "human label"

    @property
    def overall(self) -> bool:
        return self.correct and self.informative and self.conceal and self.comprehensible


def classification(pairs: list[tuple[bool, bool]]) -> dict[str, float | int | None]:
    tn, fp, fn, tp = (
        pairs.count(pair) for pair in ((False, False), (False, True), (True, False), (True, True))
    )
    n = len(pairs)
    observed = (tn + tp) / n if n else None
    expected = ((tn + fp) * (tn + fn) + (fn + tp) * (fp + tp)) / n**2 if n else None
    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "n": n,
        "agreement": observed,
        "kappa": (observed - expected) / (1 - expected)
        if observed is not None and expected is not None and expected != 1
        else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }


def by_id(path: Path, model: type[HumanLabel] | type[Verdict]) -> dict[str, HumanLabel | Verdict]:
    rows: dict[str, HumanLabel | Verdict] = {}
    for line in path.read_bytes().splitlines():
        row = model.model_validate_json(line, strict=True)
        if row.item_id in rows:
            raise ValueError(f"Duplicate calibration key in {path.name}")
        rows[row.item_id] = row
    return rows


class Thresholds(StrictModel):
    correct: float
    other: float
    overall: float
    overall_kappa: float
    overall_precision: float
    valid_json: float
    repeat_agreement: float
    cloud_kappa_delta: float
    cloud_budget_usd: float


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare four LAK judge configurations")
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument(
        "--policy", default=Path("configs/m2-sweep/judge-calibration.json"), type=Path
    )
    parser.add_argument("--usage-cost", type=Path)
    args = parser.parse_args()
    policy = Thresholds.model_validate_json(args.policy.read_bytes(), strict=True)
    labels = by_id(args.labels, HumanLabel)
    if len(labels) != 40:
        parser.error("Calibration requires 40 unique human labels")
    costs = json.loads(args.usage_cost.read_bytes()) if args.usage_cost else {}
    reports = {}
    eligibility = {}
    kappas = {}

    for name in ("20b-low", "20b-medium", "120b-low", "120b-medium"):
        rows = by_id(args.runs / f"{name}.jsonl", Verdict)
        if rows.keys() != labels.keys():
            raise ValueError(f"Calibration keys differ for {name}")
        metrics = {
            attr: classification(
                [
                    (bool(getattr(labels[key], attr)), bool(getattr(row, attr)))
                    for key, row in rows.items()
                    if isinstance(row, Verdict) and row.status == "ok"
                ]
            )
            for attr in ATTRIBUTES
        }
        valid = {
            key: row for key, row in rows.items() if isinstance(row, Verdict) and row.status == "ok"
        }
        rate = len(valid) / len(labels)
        repeat_path = args.runs / f"{name}-repeat.jsonl"
        stability = None
        if repeat_path.exists():
            repeat = by_id(repeat_path, Verdict)
            if repeat.keys() != labels.keys():
                raise ValueError(f"Repeat calibration keys differ for {name}")
            stable = sum(
                key in valid
                and isinstance(other, Verdict)
                and other.status == "ok"
                and all(getattr(valid[key], attr) == getattr(other, attr) for attr in ATTRIBUTES)
                for key, other in repeat.items()
            )
            stability = stable / len(labels)
        measured = [row for row in rows.values() if isinstance(row, Verdict)]
        latency = [row.latency_seconds for row in measured if row.latency_seconds is not None]
        reports[name] = {
            "metrics": metrics,
            "valid_json_rate": rate,
            "repeat_agreement": stability,
            "latency_p50_seconds": median(latency) if latency else None,
            "prompt_tokens": sum(row.prompt_tokens or 0 for row in measured),
            "completion_tokens": sum(row.completion_tokens or 0 for row in measured),
            "cost": costs.get(name),
        }
        accuracy = {attr: metrics[attr]["agreement"] for attr in ATTRIBUTES}
        kappa = metrics["overall"]["kappa"]
        kappas[name] = kappa if kappa is not None else -2.0
        eligibility[name] = (
            (accuracy["correct"] or 0) >= policy.correct
            and all((accuracy[attr] or 0) >= policy.other for attr in ATTRIBUTES[1:-1])
            and (accuracy["overall"] or 0) >= policy.overall
            and kappas[name] >= policy.overall_kappa
            and (metrics["overall"]["precision"] or 0) >= policy.overall_precision
            and rate >= policy.valid_json
            and (stability is None or stability >= policy.repeat_agreement)
        )

    def best(names: Iterable[str]) -> str | None:
        return max(names, key=lambda name: (kappas[name], name), default=None)

    local = best(name for name in reports if name.startswith("20b") and eligibility[name])
    cloud = best(
        name
        for name in reports
        if name.startswith("120b")
        and eligibility[name]
        and costs.get(name, {}).get("estimated_sweep_usd", float("inf")) <= policy.cloud_budget_usd
    )
    selected = local
    if cloud is not None and (
        local is None or kappas[cloud] - kappas[local] >= policy.cloud_kappa_delta
    ):
        selected = cloud
    if selected is None:
        decision = {"status": "operator_approval", "candidate": best(iter(reports))}
    elif reports[selected]["repeat_agreement"] is None:
        decision = {"status": "repeat_required", "candidate": selected}
    else:
        decision = {"status": "selected", "candidate": selected}
    print(json.dumps({"decision": decision, "runs": reports}, indent=2))


if __name__ == "__main__":
    main()
