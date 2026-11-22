"""Measure the first 50 accepted samples using their recorded teacher diagnoses."""

import argparse
import json
import math
import re
from pathlib import Path

from gx.hintdata.teacher.__main__ import load_config
from gx.hintdata.teacher.adapters import GemmaCounter, JsonlSource
from gx.hintdata.teacher.job import TURNS
from gx.hintdata.teacher.models import HintRow, Turn
from gx.hintdata.teacher.prompt import TeacherPrompts, diagnostic_json

KV_PATTERN = re.compile(r"GPU KV cache size:\s*([\d,]+)\s*tokens")
CONCURRENCY_PATTERN = re.compile(
    r"Maximum concurrency for ([\d,]+) tokens per request:\s*([\d.]+)x"
)


def summary(values: list[int]) -> dict[str, int]:
    ordered = sorted(values)
    return {
        "p50": ordered[math.ceil(0.50 * len(ordered)) - 1],
        "p95": ordered[math.ceil(0.95 * len(ordered)) - 1],
        "max": ordered[-1],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--hints", type=Path, required=True, help="Teacher JSONL with diagnoses")
    parser.add_argument("--startup-log", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/hintdata/teacher.yaml"))
    parser.add_argument("--prompts", type=Path, default=Path("prompts/m2_pilot"))
    args = parser.parse_args()
    config = load_config(args.config)
    prompts = TeacherPrompts(args.prompts, config.prompt_version)
    samples = JsonlSource(args.input).read(50)
    if len(samples) != 50:
        parser.error("Measurement needs 50 complete accepted JSONL rows")
    with args.hints.open("rb") as file:
        rows = {row.sample_id: row for row in map(HintRow.model_validate_json, file)}

    logs = args.startup_log.read_text(encoding="utf-8")
    kv_matches = KV_PATTERN.findall(logs)
    concurrency_matches = CONCURRENCY_PATTERN.findall(logs)
    if not kv_matches or not concurrency_matches:
        parser.error("Expected startup log with GPU KV cache size and Maximum concurrency")
    kv_tokens = int(kv_matches[-1].replace(",", ""))
    start_context, start_concurrency = concurrency_matches[-1]

    counter = GemmaCounter(config)
    lengths: dict[Turn, list[int]] = {turn: [] for turn in TURNS}
    peak_budgets: list[int] = []
    max_tokens = config.generation.max_tokens
    for sample in samples:
        row = rows.get(sample.sample_id)
        if row is None or row.model_id != config.model_id or row.revision != config.revision:
            parser.error(f"Missing matching teacher diagnosis for {sample.sample_id}")
        if row.prompt_version != config.prompt_version or "diagnosis" not in row.raw:
            parser.error(f"Missing matching pilot diagnosis turn for {sample.sample_id}")
        diagnosis = row.diagnosis
        record = diagnostic_json(diagnosis.model_dump()) if diagnosis is not None else "null"
        issue = (
            f"{diagnosis.issue_id}: {diagnosis.relevant_region}"
            if diagnosis is not None
            else "null"
        )
        budgets: list[int] = []
        for turn in TURNS:
            messages = prompts.build(sample, turn, record, issue)
            length = counter.count(messages)
            lengths[turn].append(length)
            budgets.append(length + max_tokens)
        peak_budgets.append(max(budgets))

    sample_budget = summary(peak_budgets)
    p95 = sample_budget["p95"]
    recommendation = min(8, kv_tokens // p95) if p95 <= config.context_limit else 0
    report = {
        "samples": len(samples),
        "max_tokens": max_tokens,
        "prompt_tokens_by_turn": {turn: summary(values) for turn, values in lengths.items()},
        "total_budget_by_turn": {
            turn: summary([length + max_tokens for length in values])
            for turn, values in lengths.items()
        },
        "peak_turn_budget_per_sample": sample_budget,
        "kv_tokens": kv_tokens,
        "startup_context": int(start_context.replace(",", "")),
        "startup_maximum_concurrency": float(start_concurrency),
        "proposed_max_model_len": config.context_limit,
        "proposed_max_num_seqs": recommendation or None,
    }
    print(json.dumps(report, indent=2))
    if not recommendation:
        parser.exit(1, "No viable max-num-seqs for the measured p95 and context limit\n")


if __name__ == "__main__":
    main()
