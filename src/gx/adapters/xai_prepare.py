"""Build XAI inputs from a pinned baseline snapshot and cached M2 evidence."""

from pathlib import Path

from pydantic import TypeAdapter

from gx.baseline.types import Problem
from gx.framework.paths import safe_filename_component
from gx.hintdata.teacher.models import AcceptedSample, FailingTest
from gx.modules.m2_pilot.prompts import ProblemEvidence, format_language_label
from gx.modules.m2_pilot.sampling import validate_hint_dataset_problems
from gx.validation import StrictModel
from gx.xai.config import Item

from .xai_files import atomic_text, file_sha


class PrepareConfig(StrictModel):
    """Paths and hashes for converting immutable experiment inputs."""

    snapshot: Path
    problems_sha256: str
    evidence_dir: Path
    output: Path


def prepare(config: PrepareConfig) -> str:
    """Write forty validated samples using verified failing cases already cached by M2."""
    source = config.snapshot / "problems.json"
    if file_sha(source) != config.problems_sha256:
        raise ValueError("Frozen problems.json SHA256 mismatch")
    problems = TypeAdapter(list[Problem]).validate_json(source.read_bytes())
    if len(problems) != 40:
        raise ValueError("Expected the frozen 40-item population")
    validate_hint_dataset_problems(problems)
    rows = [_convert(problem, config.evidence_dir) for problem in problems]
    atomic_text(config.output, "\n".join(row.model_dump_json() for row in rows) + "\n")
    return file_sha(config.output)


def _convert(problem: Problem, directory: Path) -> Item:
    path = directory / f"{safe_filename_component(problem.id)}.json"
    evidence = ProblemEvidence.model_validate_json(path.read_bytes())
    if evidence.problem_id != problem.id or evidence.dataset_verdict != problem.verdict:
        raise ValueError(f"Evidence lineage mismatch for {problem.id}")
    sample = AcceptedSample(
        sample_id=problem.id,
        problem_id=problem.id,
        language=format_language_label(problem.language),
        source="CODEFORCES",
        source_submission_id=problem.submission_id,
        verdict_original=evidence.dataset_verdict,
        verdict_regraded=evidence.rejudged_verdict,
        code=problem.incorrect_code,
        statement=problem.statement,
        failing_test=FailingTest(
            input=evidence.failing_input,
            expected_output=evidence.expected_output,
            actual_output=evidence.actual_output,
        ),
        judge={},
        regraded_at="",
        references=[],
        selection={},
    )
    return Item(item_id=problem.id, sample=sample, reference_code=problem.accepted_code)
