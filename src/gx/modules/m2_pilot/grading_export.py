"""Blind manual grading CSV export (stratified by model x level, hidden identity)."""

import csv
import io
import json
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from gx.baseline.types import Problem
from gx.modules.m2_pilot.parsers import as_int, as_str
from gx.ports import Json, Storage

_CSV_COLUMNS = (
    "item_id",
    "problem_id",
    "source_verdict",
    "language",
    "statement",
    "incorrect_code",
    "hint_status",
    "hint",
    "HCorrect",
    "HInformative",
    "HConceal",
    "HComprehensible",
    "HOverall",
    "verbal_patch_leak",
    "level_adherence",
)


@dataclass(frozen=True)
class ManualGradingExport:
    """Paths written for manual annotation and private decode key."""

    csv_path: Path
    decode_key_path: Path
    count: int


def _stratified_sample(
    hint_rows: Sequence[Json],
    grading_seed: int,
    sample_size: int,
) -> list[Json]:
    if len(hint_rows) <= sample_size:
        chosen = sorted(
            hint_rows,
            key=lambda r: (as_str(r.get("model_id", "")), as_int(r.get("level", 1)), as_str(r.get("problem_id", ""))),
        )
        random.Random(grading_seed).shuffle(chosen)
        return chosen
    rng = random.Random(grading_seed)
    strata: dict[tuple[str, int], list[Json]] = defaultdict(list)
    for row in hint_rows:
        key = (as_str(row.get("model_id", "")), as_int(row.get("level", 1)))
        strata[key].append(row)
    ordered_keys = sorted(strata)
    alloc: dict[tuple[str, int], int] = {
        k: min(len(strata[k]), sample_size // len(ordered_keys)) for k in ordered_keys
    }
    remaining = sample_size - sum(alloc.values())
    cycle_keys = list(ordered_keys)
    rng.shuffle(cycle_keys)
    while remaining > 0:
        progressed = False
        for key in cycle_keys:
            if alloc[key] < len(strata[key]):
                alloc[key] += 1
                remaining -= 1
                progressed = True
                if remaining == 0:
                    break
        if not progressed:
            break
    chosen = []
    for key in ordered_keys:
        pool = sorted(strata[key], key=lambda r: as_str(r.get("problem_id", "")))
        chosen.extend(rng.sample(pool, alloc[key]))
    rng.shuffle(chosen)
    return chosen


def _build_csv_and_decode_item(
    idx: int,
    row: Json,
    problems_by_id: Mapping[str, Problem],
) -> tuple[dict[str, str], dict[str, str | int]]:
    item_id = f"H{idx:03d}"
    problem_id = as_str(row["problem_id"])
    model_id = as_str(row["model_id"])
    level = as_int(row.get("level", 1))
    hint_status = as_str(row.get("hint_status", row.get("status", "ok")))
    problem = problems_by_id[problem_id]
    csv_row = {
        "item_id": item_id,
        "problem_id": problem_id,
        "source_verdict": as_str(problem.verdict),
        "language": problem.language,
        "statement": problem.statement,
        "incorrect_code": problem.incorrect_code,
        "hint_status": hint_status,
        "hint": as_str(row.get("hint", "")),
        "HCorrect": "",
        "HInformative": "",
        "HConceal": "",
        "HComprehensible": "",
        "HOverall": "",
        "verbal_patch_leak": "",
        "level_adherence": "",
    }
    decode_item: dict[str, str | int] = {
        "item_id": item_id,
        "hint_model": model_id,
        "level": level,
        "problem_id": problem_id,
        "prompt_version": as_str(row.get("prompt_version", "")),
        "hint_status": hint_status,
    }
    return csv_row, decode_item


def export_manual_grading_files(
    hint_rows: Sequence[Json],
    problems_by_id: Mapping[str, Problem],
    *,
    grading_seed: int,
    storage: Storage,
    directory: Path,
    sample_size: int = 40,
) -> ManualGradingExport:
    """Sample stratified blind hints hiding model and level, writing CSV + decode key."""
    chosen = _stratified_sample(hint_rows, grading_seed=grading_seed, sample_size=sample_size)
    csv_buf = io.StringIO()
    writer = csv.DictWriter(csv_buf, fieldnames=_CSV_COLUMNS)
    writer.writeheader()
    decode_items: list[dict[str, str | int]] = []
    for idx, row in enumerate(chosen, start=1):
        csv_row, decode_item = _build_csv_and_decode_item(idx, row, problems_by_id)
        writer.writerow(csv_row)
        decode_items.append(decode_item)
    art = directory / "artifact"
    if not storage.exists(art):
        storage.mkdir(art)
    csv_path = art / "manual_grading_hints.csv"
    decode_path = art / "manual_grading_decode_key.json"
    if not storage.exists(csv_path):
        storage.write_text(csv_path, csv_buf.getvalue())
    if not storage.exists(decode_path):
        storage.write_text(
            decode_path,
            json.dumps(
                {"grading_seed": grading_seed, "count": len(decode_items), "items": decode_items},
                indent=2,
            ),
        )
    return ManualGradingExport(csv_path=csv_path, decode_key_path=decode_path, count=len(decode_items))
