"""CPU-only candidate bug lines based on reference differences and failure evidence."""

from difflib import SequenceMatcher

from gx.validation import StrictModel

from .config import Item


class Proposal(StrictModel):
    """An unreviewed suggestion with evidence for a human reviewer."""

    item_id: str
    lines: list[int]
    status: str = "proposed"
    reason: str
    verdict: str
    failing_input: str
    expected_output: str | None
    actual_output: str | None


def propose(item: Item) -> Proposal:
    """Find differing nonblank source regions and prioritize observed output values."""
    student = item.sample.code.splitlines()
    reference = item.reference_code.splitlines()
    matcher = SequenceMatcher(
        None,
        [line.strip() for line in student],
        [line.strip() for line in reference],
        autojunk=False,
    )
    differing: set[int] = set()
    for operation, start, end, _, _ in matcher.get_opcodes():
        if operation != "equal":
            differing.update(i + 1 for i in range(start, end) if student[i].strip())
        if operation == "insert" and student:
            differing.add(min(start + 1, len(student)))
    test = item.sample.failing_test
    actual = (test.actual_output or "").strip()
    expected = (test.expected_output or "").strip()
    prioritized = [
        line
        for line in sorted(differing)
        if actual and actual != expected and actual in student[line - 1].split()
    ]
    lines = prioritized or sorted(differing)
    reason = (
        "Dòng khác lời giải tham chiếu và chứa giá trị quan sát từ test sai."
        if prioritized
        else "Đối chiếu vùng khác lời giải tham chiếu với verdict và test sai kèm theo."
        if lines
        else "Đối chiếu tĩnh chưa cho thấy vùng khác biệt để đề xuất."
    )
    return Proposal(
        item_id=item.item_id,
        lines=lines,
        reason=reason,
        verdict=item.sample.verdict_regraded,
        failing_input=test.input,
        expected_output=test.expected_output,
        actual_output=test.actual_output,
    )
