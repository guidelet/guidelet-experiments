"""Build XAI inputs from a pinned baseline snapshot and cached M2 evidence."""

from pathlib import Path
from typing import Literal, Self

from pydantic import Field, PositiveInt, TypeAdapter, model_validator

from gx.baseline.types import Problem
from gx.framework.paths import safe_filename_component
from gx.hintdata.teacher.models import AcceptedSample, FailingTest
from gx.modules.m2_pilot.prompts import ProblemEvidence, format_language_label
from gx.modules.m2_pilot.sampling import validate_hint_dataset_problems
from gx.validation import StrictModel
from gx.xai.config import Item, PrepareManifest, ProposalConfig

from .xai_files import atomic_text, file_sha

ALLOWED_REJUDGED_VERDICTS: frozenset[str] = frozenset({"AC", "WA", "TLE", "RE", "CE", "MLE", "OLE"})
PINNED_SNAPSHOT_SIZES: frozenset[int] = frozenset({36, 40})


class PrepareConfig(StrictModel):
    """Paths, hashes and explicit population rules for converting experiment inputs.

    Implicit defaults for ``exclude_ac`` (True) and ``expected_items`` (None) are
    permitted only when ``mode == "smoke"``. Official runs (``mode == "full"``,
    the default) must declare both ``exclude_ac`` and ``expected_items = n``
    explicitly in YAML.
    """

    snapshot: Path
    problems_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    evidence_dir: Path
    output: Path
    manifest: Path | None = None
    mode: Literal["smoke", "full"] = "full"
    exclude_ac: bool | None = None
    expected_items: PositiveInt | None = None

    @model_validator(mode="after")
    def check_population_policy(self) -> Self:
        """Require explicit AC-exclusion and population size for official runs."""
        if self.mode == "full" and (self.exclude_ac is None or self.expected_items is None):
            raise ValueError(
                "Official prepare (mode='full') requires explicit exclude_ac and expected_items; "
                "defaults are allowed only for mode='smoke'"
            )
        if self.expected_items is not None and not (3 <= self.expected_items <= 40):
            raise ValueError("expected_items must be between 3 and 40")
        return self

    @property
    def effective_exclude_ac(self) -> bool:
        """Resolve smoke-only default (True) without allowing implicit official defaults."""
        return True if self.exclude_ac is None else self.exclude_ac

    @property
    def manifest_path(self) -> Path:
        """Return explicit manifest path or default sidecar next to output."""
        return self.manifest or self.output.with_suffix(".prepare.json")


class SnapshotProposalConfig(StrictModel):
    """Input for CPU proposals when only the frozen failing test is available."""

    snapshot: Path
    problems_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    output: Path
    proposal: ProposalConfig


def prepare(config: PrepareConfig) -> PrepareManifest:
    """Write validated non-AC samples and a provenance manifest from cached M2 evidence."""
    problems = _load_problems(config.snapshot, config.problems_sha256)
    exclude_ac = config.effective_exclude_ac
    rows: list[Item] = []
    excluded_ac: list[str] = []
    verdict_mismatches = 0
    for problem in problems:
        evidence = _load_evidence(problem, config.evidence_dir)
        if evidence.mismatch:
            verdict_mismatches += 1
        if evidence.rejudged_verdict == "AC":
            if not exclude_ac:
                raise ValueError(f"Rejudged AC problem {problem.id} requires exclude_ac=true")
            excluded_ac.append(problem.id)
            continue
        rows.append(_convert(problem, evidence))
    if not rows:
        raise ValueError("No non-AC items remaining after evidence filtering")
    if config.expected_items is not None and len(rows) != config.expected_items:
        raise ValueError(f"Expected {config.expected_items} prepared items, got {len(rows)}")
    atomic_text(config.output, "\n".join(row.model_dump_json() for row in rows) + "\n")
    summary = PrepareManifest(
        problems_sha256=config.problems_sha256,
        items_sha256=file_sha(config.output),
        count=len(rows),
        exclude_ac=exclude_ac,
        excluded_ac=tuple(excluded_ac),
        verdict_mismatches=verdict_mismatches,
    )
    atomic_text(config.manifest_path, summary.model_dump_json(indent=2) + "\n")
    return summary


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
    if len(problems) not in PINNED_SNAPSHOT_SIZES:
        raise ValueError(
            f"Expected a pinned eval-hint-v1 snapshot of 36 or 40 problems, got {len(problems)}"
        )
    validate_hint_dataset_problems(problems)
    return problems


def _load_evidence(problem: Problem, directory: Path) -> ProblemEvidence:
    path = directory / f"{safe_filename_component(problem.id)}.json"
    evidence = ProblemEvidence.model_validate_json(path.read_bytes())
    if (
        evidence.problem_id != problem.id
        or evidence.dataset_verdict != problem.verdict
        or evidence.rejudged_verdict not in ALLOWED_REJUDGED_VERDICTS
        or evidence.mismatch != (evidence.rejudged_verdict != evidence.dataset_verdict)
    ):
        raise ValueError(f"Evidence lineage mismatch for {problem.id}")
    return evidence


def _convert(problem: Problem, evidence: ProblemEvidence) -> Item:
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
