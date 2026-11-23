"""Build XAI inputs from a pinned baseline snapshot and cached M2 evidence."""

from pathlib import Path

from pydantic import Field, TypeAdapter

from gx.baseline.types import Problem
from gx.framework.paths import safe_filename_component
from gx.hintdata.teacher.models import AcceptedSample, FailingTest
from gx.modules.m2_pilot.prompts import ProblemEvidence, format_language_label
from gx.modules.m2_pilot.sampling import validate_hint_dataset_problems
from gx.validation import StrictModel
from gx.xai.config import Item, ProposalConfig

from .xai_files import atomic_text, file_sha


class PrepareConfig(StrictModel):
    """Paths and hashes for converting immutable experiment inputs."""

    snapshot: Path
    problems_sha256: str
    evidence_dir: Path
    output: Path


class SnapshotProposalConfig(StrictModel):
    """Input for CPU proposals when only the frozen failing test is available."""

    snapshot: Path
    problems_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    output: Path
    proposal: ProposalConfig


def prepare(config: PrepareConfig) -> str:
    """Write forty validated samples using verified failing cases cached by M2."""
    problems = _load_problems(config.snapshot, config.problems_sha256)
    rows = [_convert(problem, config.evidence_dir) for problem in problems]
    atomic_text(config.output, "\n".join(row.model_dump_json() for row in rows) + "\n")
    return file_sha(config.output)


def snapshot_items(config: SnapshotProposalConfig) -> list[Item]:
    """Read frozen failing inputs and references, marking actual output missing."""
    items = []
    for problem in _load_problems(config.snapshot, config.problems_sha256):
        test = problem.failing_test
        verdict = problem.verdict
        if test is None or verdict is None:
            raise ValueError(f"Missing frozen failure evidence for {problem.id}")
        items.append(
            _item(
                problem,
                verdict,
                verdict,
                FailingTest(
                    input=test.input,
                    expected_output=test.output,
                    actual_output=None,
                ),
            )
        )
    return items


def _load_problems(snapshot: Path, expected_sha: str) -> list[Problem]:
    source = snapshot / "problems.json"
    if file_sha(source) != expected_sha:
        raise ValueError("Frozen problems.json SHA256 mismatch")
    problems = TypeAdapter(list[Problem]).validate_json(source.read_bytes())
    if len(problems) != 40:
        raise ValueError("Expected the frozen 40-item population")
    validate_hint_dataset_problems(problems)
    return problems


def _convert(problem: Problem, directory: Path) -> Item:
    path = directory / f"{safe_filename_component(problem.id)}.json"
    evidence = ProblemEvidence.model_validate_json(path.read_bytes())
    if evidence.problem_id != problem.id or evidence.dataset_verdict != problem.verdict:
        raise ValueError(f"Evidence lineage mismatch for {problem.id}")
    return _item(
        problem,
        evidence.dataset_verdict,
        evidence.rejudged_verdict,
        FailingTest(
            input=evidence.failing_input,
            expected_output=evidence.expected_output,
            actual_output=evidence.actual_output,
        ),
    )


def _item(problem: Problem, original: str, verdict: str, test: FailingTest) -> Item:
    sample = AcceptedSample(
        sample_id=problem.id,
        problem_id=problem.id,
        language=format_language_label(problem.language),
        source="CODEFORCES",
        source_submission_id=problem.submission_id,
        verdict_original=original,
        verdict_regraded=verdict,
        code=problem.incorrect_code,
        statement=problem.statement,
        failing_test=test,
        judge={},
        regraded_at="",
        references=[],
        selection={},
    )
    return Item(item_id=problem.id, sample=sample, reference_code=problem.accepted_code)
