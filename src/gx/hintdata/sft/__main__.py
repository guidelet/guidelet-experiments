import argparse
import json
import re
import subprocess
from collections import Counter
from functools import cache
from importlib.metadata import version
from pathlib import Path

import yaml

from gx.hintdata.regrade.local import _writer_lock, json_line
from gx.hintdata.sampling.ids import codeforces_id
from gx.hintdata.teacher.models import LEVELS, AcceptedSample, HintRow
from gx.hintdata.teacher.prompt import TeacherPrompts
from gx.ports import Json

from .config import Config
from .lingua import Lingua
from .local import Checkpoint, Snapshot, publish
from .pipeline import Joined, JudgeVerdict, build_examples, join, prefilter, split_examples
from .rules import HintFilter

FILTER_STEPS = (
    "input",
    "eligible",
    "teacher_parse_error",
    "teacher_context_overflow",
    "teacher_server_error",
    "insufficient_evidence",
    "after_code",
    "code_block",
    "reference_overlap",
    "after_lingua",
    "not_vietnamese",
)
JUDGE_STEPS = (
    "judge_input",
    "judge_missing",
    "judge_not_ok",
    "judge_ok",
    "judge_overall_false",
    "judge_pass",
)


def _load_batch(
    config: Config, previous: dict[str, Json] | None = None
) -> tuple[list[Joined], dict[str, Json]]:
    joined: list[Joined] = []
    inputs: dict[str, Json] = {}
    for batch in config.batches:
        snapshots: dict[str, Snapshot] = {}
        for name in ("hints", "accepted", "manifest"):
            key = f"{batch.batch}:{name}"
            if name == "manifest" and previous is not None:
                inputs[key] = previous[key]
                continue
            path: Path = getattr(batch, name)
            snapshot = Snapshot.read(
                path,
                previous[key]["bytes"] if previous is not None else None,
                live=name != "manifest" and previous is None,
            )
            metadata = snapshot.metadata()
            if previous is not None and metadata != previous[key]:
                raise ValueError(f"Prefilter input snapshot changed: {path}")
            inputs[key] = metadata
            snapshots[name] = snapshot
        joined.extend(
            join(
                batch.batch,
                map(AcceptedSample.model_validate_json, snapshots["accepted"].lines()),
                map(HintRow.model_validate_json, snapshots["hints"].lines()),
            )
        )
    return joined, inputs


def _counts(counts: dict[str, Counter[str]], stages: tuple[str, ...]) -> Json:
    return {
        str(batch): {
            level: {stage: counts.get(f"{batch}:{level}", Counter())[stage] for stage in stages}
            for level in LEVELS
        }
        for batch in (1, 2)
    }


def _prefilter(config: Config, metadata: Json) -> Json:
    rows, inputs = _load_batch(config)
    detector_version = version("lingua-language-detector")
    checkpoint = config.output / "prefilter-checkpoint.jsonl"
    with Checkpoint(checkpoint) as saved:
        items, counts = prefilter(rows, HintFilter(config.rules, Lingua()), saved, detector_version)
    output = publish(config.output / "prefiltered.jsonl", b"".join(map(json_line, items)))
    return {
        **metadata,
        "inputs": inputs,
        "outputs": {"prefiltered": output, "checkpoint": Snapshot.read(checkpoint).metadata()},
        "lingua_version": detector_version,
        "counts_by_batch_level": _counts(counts, FILTER_STEPS),
        "prefiltered": len(items),
    }


def _keyed(rows: list[Json]) -> dict[str, Json]:
    indexed: dict[str, Json] = {}
    for row in rows:
        key: str = row["item_id"]
        if key in indexed:
            raise ValueError(f"Duplicate item_id: {key}")
        indexed[key] = row
    return indexed


def _eval_check(config: Config, examples: list[Json], inputs: dict[str, Json]) -> Json:
    overlap: Json = {}
    problems = {codeforces_id(row["problem_id"]) for row in examples}
    for name, dataset in config.evaluation.items():
        snapshot = Snapshot.read(dataset.path)
        fingerprint = snapshot.metadata()
        if fingerprint["sha256"] != dataset.sha256:
            raise ValueError(f"Evaluation SHA-256 mismatch: {dataset.path}")
        ids = {
            codeforces_id(row[dataset.id_field])
            for row in json.loads(snapshot.data)[dataset.collection]
        }
        if not ids:
            raise ValueError(f"Missing evaluation IDs: {dataset.path}")
        overlap[name] = len(problems & ids)
        inputs[name] = fingerprint
    if any(overlap.values()):
        raise ValueError(f"SFT examples overlap with evaluation sets: {overlap}")
    return overlap


def _split_stats(examples: list[Json]) -> Json:
    return {
        "examples": len(examples),
        "by_type": dict(
            Counter("diagnosis" if x["level"] == "diagnosis" else "hint" for x in examples)
        ),
        "by_batch_level": dict(Counter(f"{x['batch']}:{x['level']}" for x in examples)),
        "problems": len({codeforces_id(x["problem_id"]) for x in examples}),
    }


def _build(config: Config, metadata: Json) -> Json:
    source_manifest = Snapshot.read(config.output / "prefilter_manifest.json")
    report: Json = json.loads(source_manifest.data)
    if report["config"]["rules"] != config.rules.model_dump(mode="json"):
        raise ValueError("Prefilter rules differ from SFT configuration")
    rows, inputs = _load_batch(config, report["inputs"])
    filtered = Snapshot.read(config.output / "prefiltered.jsonl")
    if filtered.metadata() != report["outputs"]["prefiltered"]:
        raise ValueError("Prefilter output SHA-256 mismatch")
    items = _keyed([json.loads(line) for line in filtered.lines()])
    verdict_file = Snapshot.read(config.verdicts)
    verdicts: dict[str, JudgeVerdict] = {}
    for line in verdict_file.lines():
        verdict = JudgeVerdict.model_validate_json(line)
        if verdict.item_id in verdicts:
            raise ValueError(f"Duplicate judge item_id: {verdict.item_id}")
        if verdict.item_id not in items:
            raise ValueError(f"Unknown judge item_id: {verdict.item_id}")
        verdicts[verdict.item_id] = verdict
    inputs.update(
        prefilter_manifest=source_manifest.metadata(),
        prefiltered=filtered.metadata(),
        judge_verdicts=verdict_file.metadata(),
    )
    counts = {
        f"{batch}:{level}": Counter(report["counts_by_batch_level"][str(batch)][level])
        for batch in (1, 2)
        for level in LEVELS
    }

    @cache
    def load_prompts(prompt_version: str) -> TeacherPrompts:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", prompt_version):
            raise ValueError(f"Invalid teacher prompt version: {prompt_version}")
        prompts = TeacherPrompts(config.prompts, prompt_version)
        for name in prompts.templates:
            path = config.prompts / prompt_version / f"{name}.txt"
            inputs[f"prompt:{prompt_version}:{name}"] = Snapshot.read(path).metadata()
        return prompts

    checkpoint = config.output / "sft-checkpoint.jsonl"
    with Checkpoint(checkpoint) as saved:
        examples = build_examples(rows, items, verdicts, load_prompts, saved, counts)
    overlap = _eval_check(config, examples, inputs)
    train, val = split_examples(examples, config.split)
    outputs = {
        "train": publish(config.output / "sft_train.jsonl", b"".join(map(json_line, train))),
        "val": publish(config.output / "sft_val.jsonl", b"".join(map(json_line, val))),
        "checkpoint": Snapshot.read(checkpoint).metadata(),
    }
    return {
        **metadata,
        "inputs": inputs,
        "outputs": outputs,
        "eval_overlap": overlap,
        "counts_by_batch_level": _counts(counts, FILTER_STEPS + JUDGE_STEPS),
        "train": _split_stats(train),
        "val": _split_stats(val),
        "total": _split_stats(examples),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter hints and build SFT examples.")
    parser.add_argument("command", choices=("prefilter", "build"))
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    config = Config.model_validate(yaml.safe_load(args.config.read_bytes()))
    config.output.mkdir(parents=True, exist_ok=True)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    metadata = {"git_sha": sha, "config": config.model_dump(mode="json")}
    with _writer_lock(config.output / ".writer.lock"):
        if args.command == "prefilter":
            report = _prefilter(config, metadata)
            manifest = "prefilter_manifest.json"
        else:
            report = _build(config, metadata)
            manifest = "sft_manifest.json"
        publish(config.output / manifest, json_line(report))
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
