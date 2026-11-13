"""Prompt loading, evidence formatting, and template rendering for MOD-M2-pilot."""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from gx.baseline.types import Language, Problem
from gx.modules.m2_pilot.conditions import PreparedHint
from gx.modules.m2_pilot.parsers import DiagnosticRecord
from gx.validation import StrictModel

_PLACEHOLDER_PATTERN = re.compile(r"\{\{([a-zA-Z0-9_]+)\}\}")
_LANGUAGE_LABELS: dict[Language, str] = {
    "python": "Python 3",
    "cpp": "C++17",
}
_REQUIRED_TEMPLATE_FILES: tuple[str, ...] = (
    "diagnose_system.txt",
    "diagnose_user.txt",
    "hint_system.txt",
    "hint_user.txt",
    "student_system.txt",
    "student_user.txt",
)


@dataclass(frozen=True)
class PromptTemplates:
    """Loaded versioned prompt templates for diagnosis, hint synthesis, and student repair."""

    diagnose_system: str
    diagnose_user: str
    hint_system: str
    hint_user: str
    student_system: str
    student_user: str


class ProblemEvidence(StrictModel):
    """Cached incorrect-code judge evidence and dataset-verdict mismatch check."""

    problem_id: str
    dataset_verdict: str
    rejudged_verdict: str
    failing_input: str
    expected_output: str
    actual_output: str
    mismatch: bool


def format_language_label(language: Language) -> str:
    """Map dataset language identifier to human-readable prompt language label."""
    if language not in _LANGUAGE_LABELS:
        raise ValueError(f"Unsupported problem language: {language!r}")
    return _LANGUAGE_LABELS[language]


def format_numbered_code(code: str) -> str:
    """Prefix each source line with 1-based line numbers for tutor diagnosis/hints."""
    if not code:
        return ""
    lines = code.splitlines()
    return "\n".join(f"{idx}: {line}" for idx, line in enumerate(lines, start=1))


def format_verified_evidence(evidence: ProblemEvidence | None) -> str:
    """Render verified failing-test evidence without exposing hidden AC solutions."""
    if evidence is None:
        return "null"
    return "\n".join(
        [
            "evidence_id: E1",
            f"verdict: {evidence.rejudged_verdict}",
            "input:",
            evidence.failing_input,
            "expected_output:",
            evidence.expected_output,
            "actual_output:",
            evidence.actual_output,
        ]
    )


def render_template(template: str, variables: Mapping[str, str]) -> str:
    """Render double-brace `{{key}}` placeholders cleanly without breaking `{}` literals."""

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in variables:
            raise KeyError(f"Missing prompt variable {key!r}")
        return variables[key]

    return _PLACEHOLDER_PATTERN.sub(_replace, template)


def load_prompt_templates(prompts_dir: Path, prompt_version: str) -> PromptTemplates:
    """Load and validate all six template files for `prompt_version` (Q4)."""
    if not prompt_version.strip():
        raise ValueError("Missing required prompt_version (Q4)")
    folder = prompts_dir / prompt_version
    if not folder.is_dir():
        raise ValueError(f"Missing prompt directory for version {prompt_version!r} (Q4): {folder}")
    loaded: dict[str, str] = {}
    for filename in _REQUIRED_TEMPLATE_FILES:
        path = folder / filename
        if not path.is_file():
            raise ValueError(f"Missing prompt template {filename!r} (Q4) in {folder}")
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            raise ValueError(f"Empty prompt template {filename!r} (Q4) in {folder}")
        loaded[filename] = text
    return PromptTemplates(
        diagnose_system=loaded["diagnose_system.txt"],
        diagnose_user=loaded["diagnose_user.txt"],
        hint_system=loaded["hint_system.txt"],
        hint_user=loaded["hint_user.txt"],
        student_system=loaded["student_system.txt"],
        student_user=loaded["student_user.txt"],
    )


def build_diagnose_variables(
    problem: Problem,
    evidence: ProblemEvidence | None,
) -> dict[str, str]:
    """Build template variables for Phase 1 Step 1 (problem + numbered code + rejudged evidence)."""
    verdict = evidence.rejudged_verdict if evidence is not None else (problem.verdict or "null")
    return {
        "language": format_language_label(problem.language),
        "problem_statement_including_constraints_and_samples": problem.statement,
        "numbered_student_code": format_numbered_code(problem.incorrect_code),
        "verdict_or_null": verdict or "null",
        "evidence_or_null": format_verified_evidence(evidence),
    }


def build_hint_variables(
    problem: Problem,
    evidence: ProblemEvidence | None,
    record: DiagnosticRecord,
    level: int,
) -> dict[str, str]:
    """Build template variables for Phase 1 Step 2 (hint at cumulative disclosure L1..L4)."""
    base = build_diagnose_variables(problem, evidence)
    record_json = json.dumps(record.model_dump(), ensure_ascii=False, indent=2)
    base["issue_id_and_relevant_region_without_a_repair"] = (
        f"{record.issue_id}: {record.relevant_region}"
    )
    base["validated_diagnostic_record"] = record_json
    base["level"] = f"L{level}"
    return base


def build_student_variables(problem: Problem, prepared_hint: PreparedHint) -> dict[str, str]:
    """Build template variables for student repair without failing-test leakage."""
    visible_diag = f"Verdict: {problem.verdict}" if problem.verdict else "null"
    return {
        "language": format_language_label(problem.language),
        "problem_statement_including_constraints_and_samples": problem.statement,
        "original_student_code_without_line_number_prefixes": problem.incorrect_code,
        "identical_student_visible_diagnostics_in_all_conditions_or_null": visible_diag,
        "true_or_false": "true" if prepared_hint.available else "false",
        "exact_hint_text_or_empty_string": prepared_hint.hint_text,
    }
