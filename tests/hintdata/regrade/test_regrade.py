import hashlib
import json
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest

from gx.baseline.types import Judgment, Problem
from gx.hintdata.regrade import JudgeError, Regrade, RunSettings, UnsupportedLanguage
from gx.hintdata.regrade.local import Export, JsonlResults, OpenR1, json_line
from gx.hintdata.sampling import Selection, Submission
from gx.ports import Json


class Rows:
    def revision(self, repo: str) -> str:
        return "revision"

    def rows(self, repo: str, revision: str, prefix: str) -> Iterator[Json]:
        assert repo == "open-r1/codeforces"
        assert revision == "revision"
        if prefix == "verifiable/train-":
            for number in range(120):
                yield {
                    "id": f"{number}/A",
                    "contest_id": number,
                    "contest_start": 0,
                    "time_limit": 1,
                    "memory_limit": 128,
                    "input_mode": "stdio",
                    "official_tests": [{"input": "42", "output": "42"}],
                    "examples": [{"input": "wrong source", "output": "wrong"}],
                }


class FakeJudge:
    image_id = "fake"

    def __init__(self, actions: list[str], on_discover: Callable[[], None] | None = None) -> None:
        self.actions = iter(actions)
        self.on_discover = on_discover
        self.calls = 0

    def discover_languages(self) -> None:
        if self.on_discover is not None:
            self.on_discover()

    def evaluate(self, problem: Problem, code: str, language: str) -> Judgment:
        self.calls += 1
        action = next(self.actions)
        if action == "interrupt":
            raise KeyboardInterrupt
        if action == "error":
            raise JudgeError("timeout")
        if action == "unsupported":
            raise UnsupportedLanguage(language)
        if action == "AC":
            return Judgment("AC")
        return Judgment("RE", problem.tests[0], "43")


def _export(root: Path, count: int) -> Export:
    data = b"".join(
        json_line(
            Submission(
                source="CODEFORCES",
                source_submission_id=str(number),
                language="PYTHON",
                code="print(43)",
                problem_id=f"codeforces-{number}A",
                statement="statement",
                verdict="WA",
                failing_test=None,
                references=[],
            ).model_dump()
        )
        for number in range(count)
    )
    path = root / "finetune.jsonl"
    manifest = root / "finetune.jsonl.manifest.json"
    path.write_bytes(data)
    manifest.write_bytes(
        json_line(
            {
                "sha256": hashlib.sha256(data).hexdigest(),
                "schema_version": "finetune-v1",
                "row_count": count,
            }
        )
    )
    return Export(path, manifest, "CODEFORCES")


def _run(
    export: Export,
    store: JsonlResults,
    judge: FakeJudge,
    target: int,
    max_attempted: int | None = None,
) -> Json:
    settings = RunSettings(
        Selection(
            source="CODEFORCES", seed=42, target_accepted=target, max_per_problem=2, languages="all"
        ),
        "revision",
        1,
        "sha",
        "fake",
        max_attempted=max_attempted,
    )
    official = OpenR1(Rows(), settings.revision)
    job = Regrade(export, official, store, judge, lambda: datetime(2026, 11, 22, tzinfo=UTC))
    with store.lock():
        return job.run(settings, dict, {})


def test_resume_and_stop_at_target(tmp_path: Path) -> None:
    export = _export(tmp_path, 121)
    root = tmp_path / "output"
    store = JsonlResults(root)
    first = FakeJudge(["AC", "unsupported", "RE", "interrupt"])
    with pytest.raises(KeyboardInterrupt):
        _run(export, store, first, 2)
    assert first.calls == 4
    accepted_path = root / "accepted.jsonl"
    assert accepted_path.read_bytes().endswith(b"\n")
    assert json.loads((root / "manifest.json").read_bytes())["status"] == "paused"
    with accepted_path.open("ab") as file:
        file.write(b'{"interrupted"')
    second = FakeJudge(["RE"])
    report = _run(export, store, second, 2)
    assert second.calls == 1
    assert report["no_tests"] == 1
    assert report["problems_with_tests"] == 120
    assert report["mean_tests_per_problem"] == 1
    assert report["accepted"] == 2
    assert report["status"] == "complete"
    assert report["rejected"] == {"regraded_ac": 1, "unsupported_language": 1}
    assert report["verdict_matrix"] == {"WA": {"AC": 1, "RTE": 2}}
    rows = [json.loads(line) for line in accepted_path.read_bytes().splitlines()]
    assert len(rows) == 2 and len({row["sample_id"] for row in rows}) == 2
    assert rows[0]["failing_test"] == {
        "input": "42",
        "expected_output": "42",
        "actual_output": "43",
    }


def test_error_threshold(tmp_path: Path) -> None:
    store = JsonlResults(tmp_path / "output")
    judge = FakeJudge(["error"] * 6 + ["AC"] * 94)
    with pytest.raises(JudgeError, match="exceeded 5%"):
        _run(_export(tmp_path, 120), store, judge, 2)
    assert judge.calls == 100
    assert json.loads((store.root / "manifest.json").read_bytes())["processed"] == 100


def test_bad_hash_and_missing_input(tmp_path: Path) -> None:
    export = _export(tmp_path, 1)
    export.path.write_bytes(export.path.read_bytes().replace(b"print(43)", b"print(44)"))
    with pytest.raises(ValueError, match="SHA-256"):
        export.load()
    export.path.unlink()
    with pytest.raises(FileNotFoundError):
        export.load()


@pytest.mark.parametrize(("max_attempted", "expected"), [(1, "paused"), (None, "complete")])
def test_manifest_status_when_queue_is_processed(
    tmp_path: Path, max_attempted: int | None, expected: str
) -> None:
    store = JsonlResults(tmp_path / "output")
    manifest = store.root / "manifest.json"

    def observe_running() -> None:
        assert json.loads(manifest.read_bytes())["status"] == "running"

    judge = FakeJudge(["AC", "AC"], on_discover=observe_running)
    report = _run(_export(tmp_path, 2), store, judge, 2, max_attempted)
    assert report["accepted"] == 0
    assert report["status"] == expected
    assert json.loads(manifest.read_bytes())["status"] == expected
