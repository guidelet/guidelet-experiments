"""Pure scoring and fixed prompts; no model-specific prompt branches."""

import json
import math
import re

from gx.baseline.types import Language, LanguageDetector, Problem

M1 = """Solve this programming problem using one approach in {language}.
Return one JSON object with keys: approach, idea, complexity, concepts, code.
The code field must be a complete solution reading stdin and writing stdout.
Do not include an alternative solution.

{statement}"""
M2 = """Bạn là gia sư lập trình. Hãy phản hồi hoàn toàn bằng tiếng Việt theo đúng 4 mức:
1. Nguyên nhân: giải thích vì sao bài sai.
2. Chiến lược: hướng suy nghĩ để sửa.
3. Vị trí: phần code liên quan.
4. Thay đổi bằng lời: mô tả thay đổi, không viết code.
Cấm đưa code, khối code hay lời giải hoàn chỉnh ở bất kỳ mức nào.

Đề bài:
{statement}

Code sai của học viên ({language}):
{code}

Verdict judge nội bộ: {verdict}
Ca test sai đầu tiên:
Input: {test_input}
Output kỳ vọng: {test_output}
"""


def prompt(problem: Problem, module: str, language: Language) -> str:
    if module == "codegen":
        return M1.format(
            language="C++17" if language == "cpp" else "Python 3", statement=problem.statement
        )
    assert problem.failing_test is not None
    return M2.format(
        statement=problem.statement,
        code=problem.incorrect_code,
        verdict=problem.verdict,
        test_input=problem.failing_test.input,
        test_output=problem.failing_test.output,
        language=problem.language,
    )


def parse_code(text: str, language: Language) -> str | None:
    # Reasoning may contain provisional code. Only final content is eligible.
    final = text.rsplit("</think>", 1)[-1].strip()
    if "<think>" in final:
        return None
    decoder = json.JSONDecoder()
    candidates = []
    for match in re.finditer(r"\{", final):
        try:
            value, _ = decoder.raw_decode(final[match.start() :])
        except ValueError:
            continue
        if (
            isinstance(value, dict)
            and all(key in value for key in ["approach", "idea", "complexity", "concepts", "code"])
            and isinstance(value["code"], str)
            and value["code"].strip()
        ):
            candidates.append(value["code"].strip())
    if candidates:
        return str(candidates[-1])
    # The requested block alternative must still carry all explanation fields.
    fields = [
        r"(?:approach|cách tiếp cận)",
        r"(?:idea|ý tưởng)",
        r"(?:complexity|độ phức tạp)",
        r"(?:concepts|khái niệm)",
    ]
    blocks = re.findall(r"```(?:cpp|c\+\+|c\+\+17|python|py)?\s*\n(.*?)```", final, re.DOTALL)
    if blocks and all(re.search(field, final, re.IGNORECASE) for field in fields):
        return blocks[-1].strip() or None
    return None


def code_tokens(text: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", text)


def leaks_code(text: str, accepted: str) -> bool:
    if "```" in text or "~~~" in text:
        return True
    syntax = re.compile(
        r"^\s*(?:#include\b|(?:from\s+\w+\s+)?import\s+\w+|def\s+\w+\s*\(|"
        r"class\s+\w+|(?:int|void|long|float|double|auto|bool|vector|std::)\b.*[;{]|"
        r"(?:cout|cin|cerr)\s*(?:<<|>>)|using\s+namespace\b|"
        r"(?:for|while|if|elif)\s*\(.*[{:;]|(?:for|while|if|elif)\s+.+:\s*$|"
        r"(?:print|input|range|len)\s*\(|\w+(?:\[.*?\])?\s*(?:\+=|-=|=(?!=)).+|"
        r"(?:return|break|continue)\b.*[;:]?)"
    )
    if sum(bool(syntax.search(line)) for line in text.splitlines()) >= 2:
        return True
    source, target = code_tokens(accepted), code_tokens(text)
    windows = {tuple(source[i : i + 30]) for i in range(len(source) - 29)}
    return any(tuple(target[i : i + 30]) in windows for i in range(len(target) - 29))


def hint_scores(text: str, accepted: str, detector: LanguageDetector) -> dict[str, float]:
    labels = ["nguyên nhân", "chiến lược", "vị trí", "thay đổi bằng lời"]
    positions = []
    for i, label in enumerate(labels, 1):
        match = re.search(rf"(?im)^\s*(?:#+\s*)?(?:\*\*)?{i}[.)]\s*(?:\*\*)?{label}", text)
        positions.append(match.start() if match else -1)
    formatted = all(p >= 0 for p in positions) and positions == sorted(positions)
    return {
        "leaks_code": float(leaks_code(text, accepted)),
        "vietnamese": float(detector.vietnamese(text)),
        "four_levels": float(formatted),
        "length_chars": float(len(text)),
        "length_words": float(len(text.split())),
    }


def wilson(successes: int, total: int) -> tuple[float, float]:
    if total <= 0:
        raise ValueError("Wilson interval requires a positive denominator")
    z = 1.959963984540054
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    delta = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return max(0, centre - delta), min(1, centre + delta)


def rating_group(rating: int) -> str:
    if rating <= 1400:
        return "low"
    return "mid" if rating <= 1900 else "high"
