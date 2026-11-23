import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml

from gx.hintdata.regrade.local import json_line
from gx.hintdata.sft.__main__ import _build, _prefilter
from gx.hintdata.sft.config import Config
from gx.hintdata.sft.lingua import Lingua
from gx.hintdata.sft.local import Checkpoint
from gx.hintdata.sft.pipeline import JudgeVerdict, build_examples, join, prefilter, split_examples
from gx.hintdata.sft.rules import HintFilter
from gx.hintdata.teacher.__main__ import load_config
from gx.hintdata.teacher.generate import SampleGeneration
from gx.hintdata.teacher.models import AcceptedSample
from gx.hintdata.teacher.ports import Completion
from gx.hintdata.teacher.prompt import TeacherPrompts
from gx.ports import Json

VI = "Hãy xem lại điều kiện biên của vòng lặp để tránh bỏ sót phần tử cuối cùng."


def test_sft_loads_judge_output_with_rationale_and_error_rows() -> None:
    success = {**_verdict("sample:L1", True).model_dump(), "rationale": "Gợi ý rõ."}
    error = {
        **success,
        **dict.fromkeys(
            ("correct", "informative", "conceal", "comprehensible", "overall", "rationale")
        ),
        "status": "parse_error",
    }
    assert JudgeVerdict.model_validate_json(json.dumps(success)).overall is True
    assert JudgeVerdict.model_validate_json(json.dumps(error)).overall is None
    with pytest.raises(ValueError, match="requires all rubric fields"):
        JudgeVerdict.model_validate({**error, "status": "ok"})


def config() -> Config:
    return Config.model_validate(yaml.safe_load(Path("configs/hintdata/sft.yaml").read_bytes()))


class Vietnamese:
    def __init__(self) -> None:
        self.calls = 0

    def vietnamese(self, text: str, threshold: float) -> bool:
        self.calls += 1
        return bool(text) and threshold == 0.8


@pytest.mark.parametrize(
    ("hint", "student", "references", "expected"),
    [
        ("Xem chiến lược.\n```python\nprint(x)\n```", "", [], "code_block"),
        ("x = a + b\ny = b - a", "", [], "code_block"),
        ("x = a + b\nXem lại giới hạn ở đây.\ny = b - a", "", [], "kept"),
        (
            "total = base + delta * count ;",
            "",
            ["total = base + delta * count;"],
            "reference_overlap",
        ),
        (
            "total = base + delta * count ;",
            "total = base + delta * count;",
            ["total = base + delta * count;"],
            "kept",
        ),
        ("total = base + delta * count", "", ["total = base + delta * count;"], "kept"),
        ("total = base + delta * count ;", "", ["total = extra + delta * count;"], "kept"),
    ],
)
def test_leak_rules(hint: str, student: str, references: list[str], expected: str) -> None:
    assert HintFilter(config().rules, Vietnamese()).evaluate(hint, student, references) == expected


def test_lingua_keeps_vietnamese_and_rejects_english() -> None:
    rules = HintFilter(config().rules, Lingua())
    assert rules.evaluate(f"{VI} `student_index` boundaryIndex", "boundaryIndex = 1", []) == "kept"
    assert (
        rules.evaluate("Check the last element before exiting the loop.", "", [])
        == "not_vietnamese"
    )


class FixtureClock:
    def now(self) -> datetime:
        return datetime(2026, 11, 23, tzinfo=UTC)


class FixtureCounter:
    def count(self, messages: list[dict[str, str]]) -> int:
        return 1


class RecordedTeacher:
    def __init__(self) -> None:
        self.prompts: list[bytes] = []

    def complete(self, messages: list[dict[str, str]]) -> Completion:
        self.prompts.append(json.dumps(messages, ensure_ascii=False).encode())
        index = len(self.prompts) - 1
        response: Json
        if index == 0:
            response = {
                "issue_id": "i1",
                "status": "supported",
                "requirement_at_risk": "range",
                "relevant_region": "line 1",
                "evidence_ids": ["E1"],
                "diagnostic_summary": "Sai giới hạn vòng lặp.",
            }
        elif index == 2:
            response = {"level": "L2", "status": "insufficient_evidence", "hint": None}
        else:
            response = {"level": f"L{index}", "status": "ok", "hint": VI}
        return Completion(json.dumps(response, ensure_ascii=False), 1, 1, "stop")


def fixture_sample() -> AcceptedSample:
    return AcceptedSample.model_validate(
        {
            "sample_id": "1000/A:42",
            "problem_id": "1000/A",
            "source": "CODEFORCES",
            "source_submission_id": "42",
            "language": "PYTHON",
            "verdict_original": "WA",
            "verdict_regraded": "WA",
            "code": "print(1)",
            "statement": "Print a number.",
            "failing_test": {"input": "", "expected_output": "2", "actual_output": "1"},
            "references": [{"code": "private reference sentinel"}],
            "judge": {},
            "regraded_at": "2026-11-23T00:00:00Z",
            "selection": {},
        }
    )


def _verdict(item_id: str, overall: bool) -> JudgeVerdict:
    return JudgeVerdict(
        item_id=item_id,
        correct=True,
        informative=True,
        conceal=True,
        comprehensible=True,
        overall=overall,
        status="ok",
        model_id="judge",
        revision="rev",
        serving_mode="http",
        prompt_version="judge-v1",
        generated_at="2026-11-23T00:00:00Z",
    )


def test_join_prefilter_resume_and_teacher_prompt_bytes(tmp_path: Path) -> None:
    teacher_cfg = load_config(Path("configs/hintdata/teacher.yaml"))
    prompts = TeacherPrompts(config().prompts, teacher_cfg.prompt_version)
    sample = fixture_sample()
    llm = RecordedTeacher()
    hint = SampleGeneration(teacher_cfg, prompts, llm, FixtureCounter(), FixtureClock()).run(sample)
    assert hint.status == "ok"
    with pytest.raises(ValueError, match="Missing accepted sample_id"):
        join(1, [], [hint])
    joined = join(1, [sample], [hint])
    detector = Vietnamese()
    rules = HintFilter(config().rules, detector)
    journal = tmp_path / "decisions.jsonl"
    with Checkpoint(journal) as checkpoint:
        items, counts = prefilter(joined, rules, checkpoint, "fixture")
    assert detector.calls == 3
    assert counts["1:L2"]["insufficient_evidence"] == 1
    assert [x["level"] for x in items] == ["L1", "L3", "L4"]
    assert all(x["batch"] == 1 for x in items)
    with journal.open("ab") as interrupted:
        interrupted.write(b'{"key":')
    with Checkpoint(journal) as checkpoint:
        assert prefilter(joined, rules, checkpoint, "fixture") == (items, counts)
    assert detector.calls == 3

    index = {item["item_id"]: item for item in items}
    verdicts = {
        key: _verdict(key, level == "L1")
        for key, level in ((item["item_id"], item["level"]) for item in items)
    }
    examples_journal = tmp_path / "examples.jsonl"
    assert counts["1:L1"]["after_lingua"] == 1
    with Checkpoint(examples_journal) as checkpoint:
        examples = build_examples(joined, index, verdicts, lambda _: prompts, checkpoint, counts)
    assert [x["level"] for x in examples] == ["L1", "diagnosis"]
    for example, recorded in zip(examples, [llm.prompts[1], llm.prompts[0]], strict=True):
        assert json.dumps(example["messages"][:-1], ensure_ascii=False).encode() == recorded
        assert example["messages"][-1]["content"] == hint.raw[example["level"]]
        assert "private reference sentinel" not in json.dumps(example["messages"])
    before = examples_journal.read_bytes()
    with Checkpoint(examples_journal) as checkpoint:
        counts = {f"1:{level}": Counter() for level in ("L1", "L2", "L3", "L4")}
        assert (
            build_examples(joined, index, verdicts, lambda _: prompts, checkpoint, counts)
            == examples
        )
    assert examples_journal.read_bytes() == before


def test_split_keeps_problem_variants_together() -> None:
    rows: list[Json] = [
        {"item_id": f"{problem}:{batch}", "problem_id": problem, "batch": batch}
        for i in range(1000, 1020)
        for problem, batch in ((f"codeforces-{i}A", 1), (f"{i}/A", 2))
    ]
    train, val = split_examples(rows, config().split)
    assert len(train) == 38
    assert len(val) == 2
    assert {row["item_id"] for row in train}.isdisjoint(row["item_id"] for row in val)
    assert val[0]["problem_id"].removeprefix("codeforces-") == val[1]["problem_id"].replace("/", "")


def test_build_uses_prefilter_snapshot_and_manifests(tmp_path: Path) -> None:
    cfg = config()
    sample = fixture_sample()
    teacher_cfg = load_config(Path("configs/hintdata/teacher.yaml"))
    prompts = TeacherPrompts(cfg.prompts, teacher_cfg.prompt_version)
    hint = SampleGeneration(
        teacher_cfg, prompts, RecordedTeacher(), FixtureCounter(), FixtureClock()
    ).run(sample)
    raw = cfg.model_dump(mode="json")
    raw["output"] = str(tmp_path / "output")
    raw["verdicts"] = str(tmp_path / "judge_verdicts.jsonl")
    for index, batch in enumerate(raw["batches"]):
        for field, content in (
            ("accepted", sample.model_dump_json() + "\n" if index == 0 else ""),
            ("hints", hint.model_dump_json() + "\n" if index == 0 else ""),
            ("manifest", '{"status":"running"}'),
        ):
            path = tmp_path / f"{index}-{field}.jsonl"
            path.write_text(content, encoding="utf-8")
            batch[field] = str(path)
    for name, dataset in raw["evaluation"].items():
        path = tmp_path / f"{name}.json"
        data = json_line({dataset["collection"]: [{dataset["id_field"]: "2000/A"}]})
        path.write_bytes(data)
        dataset.update(path=str(path), sha256=hashlib.sha256(data).hexdigest())
    cfg = Config.model_validate(raw)
    cfg.output.mkdir()
    metadata = {"git_sha": "fixture", "config": cfg.model_dump(mode="json")}
    published = _prefilter(cfg, metadata)
    (cfg.output / "prefilter_manifest.json").write_bytes(json_line(published))
    cfg.verdicts.write_bytes(json_line(_verdict("1000/A:42:L1", True).model_dump()))
    cfg.batches[0].manifest.write_text('{"status":"complete"}', encoding="utf-8")
    with cfg.batches[0].hints.open("ab") as file:
        file.write(b'{"not_in_prefilter_snapshot":true}\n')
    report = _build(cfg, metadata)
    assert report["eval_overlap"] == {"eval-hint-v1": 0, "eval-codegen-v1": 0, "eval-50": 0}
    assert report["total"]["by_type"] == {"hint": 1, "diagnosis": 1}
    assert report["counts_by_batch_level"]["1"]["L3"]["judge_missing"] == 1
    assert (
        report["outputs"]["train"]["sha256"]
        == hashlib.sha256((cfg.output / "sft_train.jsonl").read_bytes()).hexdigest()
    )
    assert _build(cfg, metadata) == report
