"""CPU-only candidate bug lines from similar references and failing-test evidence."""

import re
from difflib import SequenceMatcher
from typing import Literal

from gx.validation import StrictModel

from .config import Item, ProposalConfig

_TOKEN = re.compile(r"[^\W\d]\w*|(?<!\w)[+-]?\d+(?:\.\d+)?(?!\w)")
Method = Literal["diff", "test", "needs_manual"]


class Proposal(StrictModel):
    """An unreviewed, ranked suggestion with evidence for a human reviewer."""

    item_id: str
    lines: list[int]
    method: Method
    status: Literal["proposed", "needs_manual"]
    reason: str
    ratio: float
    verdict: str
    failing_input: str
    expected_output: str | None
    actual_output: str | None


def _changed_lines(matcher: SequenceMatcher[str], student: list[str]) -> set[int]:
    changed: set[int] = set()
    for operation, start, end, _, _ in matcher.get_opcodes():
        if operation != "equal":
            changed.update(index for index in range(start, end) if student[index])
        if operation == "insert" and student:
            neighbor = min(start, len(student) - 1)
            if student[neighbor]:
                changed.add(neighbor)
    return changed


def _test_scores(item: Item, student: list[str]) -> list[tuple[int, int]]:
    test = item.sample.failing_test
    values = set(_TOKEN.findall(test.input))
    expected = (test.expected_output or "").split()
    actual = (test.actual_output or "").split()
    observed = tuple(
        dict.fromkeys(
            token
            for index, token in enumerate(actual)
            if index >= len(expected) or token != expected[index]
        )
    )
    output_pattern = (
        re.compile("|".join(rf"(?<!\w){re.escape(token)}(?!\w)" for token in observed))
        if observed
        else None
    )
    return [
        (
            len(set(output_pattern.findall(line))) if output_pattern else 0,
            len(values.intersection(_TOKEN.findall(line))),
        )
        for line in student
    ]


def propose(item: Item, config: ProposalConfig) -> Proposal:
    """Use diff only for similar references and rank a capped set by test evidence."""
    student = [line.strip() for line in item.sample.code.splitlines()]
    reference = [line.strip() for line in item.reference_code.splitlines()]
    matcher = SequenceMatcher(None, student, reference, autojunk=False)
    ratio = matcher.ratio()
    scores = _test_scores(item, student)
    method: Method
    if ratio >= config.similarity_threshold:
        candidates = _changed_lines(matcher, student)
        method = "diff"
        reason = "Vùng khác lời giải tương đồng, ưu tiên khớp đầu ra sai rồi đến token đầu vào."
    else:
        candidates = {index for index, score in enumerate(scores) if any(score)}
        method = "test"
        reason = "Dòng chứa giá trị đầu ra sai hoặc token biến/hằng xuất hiện trong input gây lỗi."
    ordered = sorted(candidates, key=lambda index: (-scores[index][0], -scores[index][1], index))
    lines = [index + 1 for index in ordered[: config.max_lines]]
    if not lines:
        method = "needs_manual"
        reason = "Không tìm được dòng ứng viên theo bằng chứng khả dụng, cần đọc thủ công."
    test = item.sample.failing_test
    return Proposal(
        item_id=item.item_id,
        lines=lines,
        method=method,
        status="proposed" if lines else "needs_manual",
        reason=reason,
        ratio=ratio,
        verdict=item.sample.verdict_regraded,
        failing_input=test.input,
        expected_output=test.expected_output,
        actual_output=test.actual_output,
    )
