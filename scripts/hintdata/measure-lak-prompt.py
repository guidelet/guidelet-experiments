"""Measure LAK prompt lengths on CPU with the pinned tokenizer and actual template."""

import argparse
import json
import math
from collections.abc import Iterator
from importlib import import_module
from itertools import islice
from pathlib import Path

from gx.hintdata.judge.job import judge_messages
from gx.hintdata.judge.models import JudgeItem, load_config
from gx.hintdata.teacher.models import LEVELS, AcceptedSample, HintRow


def prefiltered(path: Path) -> Iterator[JudgeItem]:
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            yield JudgeItem.model_validate_json(line, strict=True)


def fixture(accepted: Path, hints: Path) -> Iterator[JudgeItem]:
    with hints.open("rb") as stream:
        rows = {
            row.sample_id: row
            for row in map(HintRow.model_validate_json, stream)
            if row.status == "ok"
        }
    with accepted.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            sample = AcceptedSample.model_validate_json(line, strict=True)
            row = rows.get(sample.sample_id)
            if row is None:
                continue
            teacher = row.model_dump(include={"model_id", "revision", "prompt_version"})
            for level in LEVELS:
                hint = row.hints[level]
                if hint and hint.status == "ok":
                    yield JudgeItem.model_validate(
                        {
                            **sample.model_dump(
                                include={
                                    "sample_id",
                                    "statement",
                                    "code",
                                    "failing_test",
                                    "references",
                                }
                            ),
                            "item_id": f"{sample.sample_id}:{level}",
                            "batch": 1,
                            "level": level,
                            "hint": hint.hint,
                            "teacher": teacher,
                        },
                        strict=True,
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
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path)
    source.add_argument("--accepted", type=Path)
    parser.add_argument("--hints", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/hint/judge-lak.yaml"))
    args = parser.parse_args()
    if args.input is not None:
        items = list(islice(prefiltered(args.input), 200))
        source_type = "prefiltered"
    else:
        if args.hints is None:
            parser.error("--accepted requires --hints from the same teacher batch")
        items = list(islice(fixture(args.accepted, args.hints), 200))
        source_type = "batch1_accepted_plus_teacher_hints"
    if len(items) != 200:
        parser.error(f"Expected 200 complete judge items, found {len(items)}")
    config = load_config(args.config)
    prompt = (Path("prompts/m2_judge") / f"{config.prompt_version}.txt").read_text(encoding="utf-8")
    tokenizer = import_module("transformers").AutoTokenizer.from_pretrained(
        config.model_id, revision=config.revision, local_files_only=True
    )
    counts = [
        len(
            tokenizer.apply_chat_template(
                judge_messages(prompt, item),
                tokenize=True,
                return_dict=False,
                add_generation_prompt=True,
                enable_thinking=config.enable_thinking,
            )
        )
        for item in items
    ]
    budgets = [count + config.max_tokens for count in counts]
    print(
        json.dumps(
            {
                "source": source_type,
                "items": len(items),
                "model_id": config.model_id,
                "revision": config.revision,
                "max_tokens": config.max_tokens,
                "prompt_tokens": summary(counts),
                "total_budget": summary(budgets),
                "context_overflow": sum(budget > config.max_model_len for budget in budgets),
            }
        )
    )


if __name__ == "__main__":
    main()
