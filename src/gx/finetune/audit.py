import hashlib
from pathlib import Path
from typing import cast

from gx.hintdata.teacher.models import AcceptedSample, HintRow
from gx.hintdata.teacher.prompt import TeacherPrompts, diagnostic_json
from gx.ports import Json

from .domain import Dataset, Example


def verify_template_hashes(directory: Path, prompt_version: str, inputs: Json) -> None:
    for name in ("diagnose_system", "diagnose_user", "hint_system", "hint_user"):
        filename = f"{name}.txt"
        keys = (f"prompt:{prompt_version}:{name}", f"prompt:{prompt_version}:{filename}")
        expected = {inputs[key]["sha256"] for key in keys if key in inputs}
        actual = hashlib.sha256((directory / prompt_version / filename).read_bytes()).hexdigest()
        if expected != {actual}:
            raise ValueError(f"Missing or mismatched teacher prompt checksum: {filename}")


def verify_teacher_prompt(dataset: Dataset, example: Example, repository: Path) -> None:
    manifest = cast(Json, dataset.source_manifest)
    batch = next(row for row in manifest["config"]["batches"] if row["batch"] == example.batch)
    sources = {}
    for name in ("accepted", "hints"):
        fingerprint = manifest["inputs"][f"{example.batch}:{name}"]
        with Path(batch[name]).open("rb") as stream:
            content = stream.read(fingerprint["bytes"])
        if hashlib.sha256(content).hexdigest() != fingerprint["sha256"]:
            raise ValueError(f"Teacher source checksum mismatch: {name}")
        sources[name] = content.splitlines()
    sample = next(
        row
        for row in map(AcceptedSample.model_validate_json, sources["accepted"])
        if row.sample_id == example.sample_id
    )
    teacher = next(
        row
        for row in map(HintRow.model_validate_json, sources["hints"])
        if row.sample_id == example.sample_id
    )
    prompts = TeacherPrompts(repository / manifest["config"]["prompts"], teacher.prompt_version)
    verify_template_hashes(
        repository / manifest["config"]["prompts"], teacher.prompt_version, manifest["inputs"]
    )
    diagnosis = teacher.diagnosis
    if example.level == "diagnosis":
        expected_messages = prompts.build(sample, "diagnosis")
    else:
        if diagnosis is None:
            raise ValueError("Teacher hint has no diagnosis")
        expected_messages = prompts.build(
            sample,
            example.level,
            diagnostic_json(diagnosis.model_dump()),
            f"{diagnosis.issue_id}: {diagnosis.relevant_region}",
        )
    for original, training in zip(expected_messages, example.messages[:-1], strict=True):
        if original["role"] != training.role or original["content"].encode(
            "utf-8"
        ) != training.content.encode("utf-8"):
            raise ValueError(f"Training prompt differs from teacher bytes: {example.item_id}")
    if teacher.raw[example.level].encode("utf-8") != example.messages[-1].content.encode("utf-8"):
        raise ValueError(f"Training completion differs from teacher bytes: {example.item_id}")
