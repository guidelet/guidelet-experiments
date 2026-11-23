import hashlib
import json
from collections.abc import Callable
from pathlib import Path

from gx.modules.m2_pilot.parsers import ChatMessage, SystemAndUserRoleStrategy
from gx.modules.m2_pilot.prompts import (
    ProblemEvidence,
    format_numbered_code,
    format_verified_evidence,
    render_template,
)

from .models import AcceptedSample, Turn


class TeacherPrompts:
    def __init__(self, root: Path, version: str) -> None:
        digest = hashlib.sha256()
        self.templates: dict[str, str] = {}
        for name in ("diagnose_system", "diagnose_user", "hint_system", "hint_user"):
            data = (root / version / f"{name}.txt").read_text(encoding="utf-8")
            if not data.strip():
                raise ValueError(f"Empty prompt template {name}")
            self.templates[name] = data
            digest.update(name.encode() + b"\0" + data.encode() + b"\0")
        self.sha256 = digest.hexdigest()
        self.roles = SystemAndUserRoleStrategy()

    def build(
        self,
        sample: AcceptedSample,
        turn: Turn,
        diagnosis: str = "null",
        issue: str = "null",
        transform: Callable[[dict[str, str]], dict[str, str]] | None = None,
    ) -> list[ChatMessage]:
        """Build the canonical M2 messages, optionally transforming field values."""
        test = sample.failing_test
        evidence = ProblemEvidence(
            problem_id=sample.problem_id,
            dataset_verdict=sample.verdict_original,
            rejudged_verdict=sample.verdict_regraded,
            failing_input=test.input,
            expected_output=test.expected_output if test.expected_output is not None else "null",
            actual_output=test.actual_output if test.actual_output is not None else "null",
            mismatch=sample.verdict_original != sample.verdict_regraded,
        )
        variables = {
            "language": sample.language,
            "problem_statement_including_constraints_and_samples": sample.statement,
            "numbered_student_code": format_numbered_code(sample.code),
            "verdict_or_null": sample.verdict_regraded,
            "evidence_or_null": format_verified_evidence(evidence),
            "issue_id_and_relevant_region_without_a_repair": issue,
            "validated_diagnostic_record": diagnosis,
            "level": turn,
        }
        if transform is not None:
            variables = transform(variables)
        stage = "diagnose" if turn == "diagnosis" else "hint"
        system = render_template(self.templates[f"{stage}_system"], variables)
        user = render_template(self.templates[f"{stage}_user"], variables)
        return self.roles.build_messages(system, user)[1]


def diagnostic_json(payload: dict[str, object]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)
