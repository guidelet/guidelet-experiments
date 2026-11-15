import json
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml

from gx.baseline.datasets import freeze_evaluations, normalized_problem
from gx.baseline.experiment import CodegenRun, HintRun
from gx.baseline.queue import QueueConfig
from gx.baseline.report import render_report, save_report
from gx.baseline.scoring import hint_scores, leaks_code, parse_code, wilson
from gx.baseline.types import (
    BackendRegistry,
    Completion,
    Generation,
    Judgment,
    Language,
    ModelFailure,
    Problem,
)
from gx.baseline.types import (
    TestCase as OfficialTest,
)
from gx.ports import Json
from tests.fakes import FakeHub, services


class FakeInference:
    def __init__(self, text: str, failures: int = 0) -> None:
        self.text, self.failures, self.calls = text, failures, 0

    def generate(self, prompt: str, settings: Generation) -> Completion:
        self.calls += 1
        if self.calls <= self.failures:
            raise ModelFailure("fake model load failure")
        return Completion(self.text, 128, 0.5, "private reasoning", 4096)


class FakeJudge:
    image_id = "sha256:fakejudge"

    def evaluate(self, problem: Problem, code: str, language: Language) -> Judgment:
        verdict = code if code in {"AC", "WA", "TLE", "RE", "CE"} else "AC"
        from typing import cast

        from gx.baseline.types import Verdict

        return Judgment(cast(Verdict, verdict), problem.tests[0] if verdict != "AC" else None)


class FakeDetector:
    def vietnamese(self, text: str) -> bool:
        return "Nguyên nhân" in text


def problem(index: int = 0) -> Problem:
    return Problem(
        id=f"{index}/A",
        contest_id=str(index),
        contest_start=1700000000,
        rating=800 if index < 14 else (1700 if index < 28 else 2200),
        statement="Add two integers.",
        time_limit=1,
        memory_limit=64,
        tests=[OfficialTest(input="2 3\n", output="5\n")],
        source_split="train",
        accepted_code="AC",
        incorrect_code="WA",
        language="cpp",
        submission_id=str(index),
        verdict="WA",
        failing_test=OfficialTest(input="2 3\n", output="5\n"),
    )


def config_file(tmp_path: Path, module: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "module": module,
                "name": "baseline-test",
                "kind": "baseline",
                "dataset": {
                    "source": "hf",
                    "repo": f"guidelet/eval-{module}",
                    "revision": "a" * 40,
                },
                "model": {"repo": "fake/model", "revision": "b" * 40},
                "baseline": {"size": "7B", "generation": {"temperature": 0.6, "max_tokens": 16384}},
            }
        ),
        encoding="utf-8",
    )
    return path


def setup_data(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    data.mkdir()
    (data / "problems.json").write_text(json.dumps([problem(i).model_dump() for i in range(40)]))
    return data


def test_codegen_lifecycle_single_run_retry_and_catalog(tmp_path: Path) -> None:
    deps, store, hub = services(tmp_path)
    hub.snapshot_path = setup_data(tmp_path)
    response = json.dumps(
        {
            "approach": "sum",
            "idea": "add",
            "complexity": "O(1)",
            "concepts": ["arithmetic"],
            "code": "AC",
        }
    )
    inference = FakeInference(response, failures=1)
    directory, metrics = CodegenRun(deps, inference, FakeJudge()).run(
        config_file(tmp_path, "codegen")
    )
    assert metrics["pass_at_1"] == 1
    assert metrics["n"] == 40
    assert metrics["peak_vram_mib"] == 4096
    assert inference.calls == 41
    assert len(store.runs) == 1
    assert next(iter(store.runs.values())).status == "FINISHED"
    assert len(hub.records) == 1
    assert (directory / "attempt-1/model_failure.json").exists()
    assert (directory / "attempt-2/artifact/attempt-2-response-00.json").exists()


def test_model_fails_exactly_twice_and_records_failed_run(tmp_path: Path) -> None:
    deps, store, hub = services(tmp_path)
    hub.snapshot_path = setup_data(tmp_path)
    inference = FakeInference("", failures=10)
    with pytest.raises(ModelFailure):
        CodegenRun(deps, inference, FakeJudge()).run(config_file(tmp_path, "codegen"))
    assert inference.calls == 2
    assert len(store.runs) == 1
    assert next(iter(store.runs.values())).status == "FAILED"
    assert len(hub.records) == 1


def test_parse_errors_remain_in_denominator(tmp_path: Path) -> None:
    deps, _, hub = services(tmp_path)
    hub.snapshot_path = setup_data(tmp_path)
    _, metrics = CodegenRun(deps, FakeInference("no code"), FakeJudge()).run(
        config_file(tmp_path, "codegen")
    )
    assert metrics["parse_error_count"] == 40
    assert metrics["ce_count"] == 0
    assert metrics["pass_at_1"] == 0


def test_hint_lifecycle_manual_sample_and_metrics(tmp_path: Path) -> None:
    deps, _, hub = services(tmp_path)
    hub.snapshot_path = setup_data(tmp_path)
    text = "1. Nguyên nhân: sai dấu.\n2. Chiến lược: kiểm tra.\n3. Vị trí: biểu thức.\n4. Thay đổi bằng lời: sửa dấu."
    directory, metrics = HintRun(deps, FakeInference(text), FakeDetector()).run(
        config_file(tmp_path, "hint")
    )
    sample = json.loads(
        (directory / "attempt-1/artifact/manual-10.json").read_text(encoding="utf-8")
    )
    assert len(sample["responses"]) == 10
    assert len({row["id"] for row in sample["responses"]}) == 10
    assert metrics["four_levels_count"] == 40
    assert metrics["vietnamese_count"] == 40
    assert metrics["leaks_code_count"] == 0


def test_scoring_final_code_and_hidden_reasoning() -> None:
    data = {"approach": "sum", "idea": "add", "complexity": "O(1)", "concepts": [], "code": "final"}
    assert parse_code("<think>```cpp\nbad\n```</think>" + json.dumps(data), "cpp") == "final"
    assert parse_code("<think>" + json.dumps(data), "cpp") is None
    assert parse_code("```cpp\nint main(){}\n```", "cpp") is None
    assert leaks_code("```python\nprint(1)\n```", "")
    assert leaks_code("int x = 1;\nreturn x;", "")
    assert leaks_code("cin >> x;\ncout << x;", "")
    assert leaks_code("x = 1\nprint(x)", "")
    accepted = " ".join(f"token{i}" for i in range(31))
    assert leaks_code(accepted, accepted)
    assert not leaks_code("Hãy xem lại điều kiện biên.", accepted)
    assert (
        hint_scores("4. Thay đổi bằng lời\n1. Nguyên nhân", "", FakeDetector())["four_levels"] == 0
    )
    lo, hi = wilson(17, 40)
    assert lo == pytest.approx(0.285, abs=0.002)
    assert hi == pytest.approx(0.578, abs=0.002)


class FakeDatasetSource:
    def revision(self, repo: str) -> str:
        return "a" * 40

    def rows(self, repo: str, revision: str, prefix: str) -> Iterator[Json]:
        if prefix == "verifiable/test-":
            return
        for i in range(40):
            p = problem(i)
            if prefix.startswith("verifiable/"):
                yield {
                    "id": p.id,
                    "contest_id": p.contest_id,
                    "contest_start": p.contest_start,
                    "rating": p.rating,
                    "title": p.statement,
                    "time_limit": p.time_limit,
                    "memory_limit": p.memory_limit,
                    "official_tests": [t.model_dump() for t in p.tests],
                    "official_tests_complete": True,
                    "input_mode": "stdio",
                    "executable": True,
                }
            else:
                verdict = (
                    "AC"
                    if prefix == "selected_accepted/"
                    else ("WA" if i < 36 else ("TLE" if i < 38 else "RE"))
                )
                yield {
                    "problem_id": p.id,
                    "programmingLanguage": "GNU C++17",
                    "source": verdict,
                    "submission_id": str(i),
                    "verdict": "UNTRUSTED_SOURCE_LABEL",
                }


def test_freeze_both_private_datasets_rejudges_and_pins(tmp_path: Path) -> None:
    hub = FakeHub()
    result = freeze_evaluations(FakeDatasetSource(), hub, FakeJudge(), tmp_path)
    assert result["codegen"]["revision"] == "b" * 40
    assert result["hint"]["revision"] == "b" * 40
    assert [p[:2] for p in hub.publications] == [
        ("guidelet/eval-codegen-v1", "dataset"),
        ("guidelet/eval-hint-v1", "dataset"),
    ]
    hints = json.loads((tmp_path / "hint/problems.json").read_text(encoding="utf-8"))
    assert len(hints) == 40
    assert sum(p["verdict"] == "WA" for p in hints) == 36
    assert sum(p["verdict"] == "TLE" for p in hints) == 2
    assert sum(p["verdict"] == "RE" for p in hints) == 2
    assert all(p["failing_test"] for p in hints)
    assert all(p["source_verdict"] == "UNTRUSTED_SOURCE_LABEL" for p in hints)


def test_incomplete_or_special_checker_problem_excluded() -> None:
    row = next(FakeDatasetSource().rows("", "", "verifiable/train-"))
    assert normalized_problem(row, "train") is not None
    assert normalized_problem({**row, "official_tests_complete": False}, "train") is None
    assert normalized_problem({**row, "generated_checker": "special"}, "train") is None
    partial = normalized_problem(
        {**row, "official_tests_complete": False, "rating": None}, "train", require_complete=False
    )
    assert partial is not None and not partial.official_tests_complete


class DisjointHintSource(FakeDatasetSource):
    """Incorrect submissions exist only for problems with partial official tests."""

    def rows(self, repo: str, revision: str, prefix: str) -> Iterator[Json]:
        if prefix != "selected_incorrect/":
            yield from super().rows(repo, revision, prefix)
        if prefix == "verifiable/test-":
            return
        template = next(super().rows(repo, revision, "verifiable/train-"))
        for i in range(40):
            key = f"{10000 + i}/A"
            if prefix.startswith("verifiable/"):
                yield {
                    **template,
                    "id": key,
                    "contest_id": str(10000 + i),
                    "official_tests_complete": False,
                    "rating": None,
                }
            else:
                code = (
                    "AC"
                    if prefix == "selected_accepted/"
                    else ("WA" if i < 36 else "TLE" if i < 38 else "RE")
                )
                yield {
                    "problem_id": key,
                    "programmingLanguage": "GNU C++17",
                    "source": code,
                    "submission_id": str(10000 + i),
                    "verdict": "UNTRUSTED_SOURCE_LABEL",
                }


def test_m2_partial_test_pool_does_not_change_m1_sample(tmp_path: Path) -> None:
    result = freeze_evaluations(DisjointHintSource(), FakeHub(), FakeJudge(), tmp_path)
    m1 = json.loads((tmp_path / "codegen/problems.json").read_text(encoding="utf-8"))
    m2 = json.loads((tmp_path / "hint/problems.json").read_text(encoding="utf-8"))
    assert {p["id"] for p in m1} == {problem(i).id for i in range(40)}
    assert all(p["official_tests_complete"] for p in m1)
    assert len(m2) == 40 and all(not p["official_tests_complete"] for p in m2)
    assert sum(p["verdict"] == "WA" for p in m2) == 36
    assert sum(p["verdict"] == "TLE" for p in m2) == 2
    assert sum(p["verdict"] == "RE" for p in m2) == 2
    assert all(p["failing_test"] for p in m2)
    assert result["source"]["m1_requires_complete_official_tests"] is True
    assert result["source"]["m2_requires_available_official_tests"] is True
    selection = json.loads((tmp_path / "hint/selection.json").read_text(encoding="utf-8"))
    assert selection["official_tests_complete"] is False


def test_registry_extends_by_registration() -> None:
    registry = BackendRegistry()
    registry.register("fake", lambda _: FakeInference("answer"))
    assert (
        registry.create("fake", "model")
        .generate("question", Generation(temperature=0, max_tokens=10))
        .text
        == "answer"
    )
    with pytest.raises(ValueError):
        registry.register("fake", lambda _: FakeInference("duplicate"))


def test_queue_order_and_cumulative_report(tmp_path: Path) -> None:
    config = QueueConfig.model_validate(
        yaml.safe_load(Path("configs/baseline/queue.yaml").read_text(encoding="utf-8"))
    )
    assert len(config.models) == 11
    assert config.models[0].repo == "Qwen/Qwen2.5-Coder-7B-Instruct"
    assert config.models[-1].quantization == "bitsandbytes"
    state: Json = {
        "status": "running",
        "results": [
            {
                "module": "hint",
                "model": "fake/model",
                "status": "FINISHED",
                "run_id": "f" * 32,
                "manual_samples": "manual-10.json",
                "metrics": {
                    "n": 40,
                    "leaks_code_count": 2,
                    "vietnamese_count": 39,
                    "four_levels_count": 38,
                    "mean_length_chars": 50,
                    "mean_length_words": 12,
                    "mean_seconds": 1,
                    "peak_vram_mib": 4000,
                },
            }
        ],
    }
    save_report(tmp_path, state)
    report = (tmp_path / "REPORT_BASELINE.md").read_text(encoding="utf-8")
    assert "2/40" in report and "39/40" in report
    assert "fake/model\t2/40\t39/40\t" in report
    state["results"].append(
        {"model": "skipped/model", "status": "SKIPPED", "reason": "two attempts"}
    )
    assert "two attempts" in render_report(state)


def test_preparation_failure_keeps_cumulative_results(tmp_path: Path) -> None:
    from gx.baseline.failure import record_failure
    from tests.fakes import FakeStore

    store = FakeStore()
    run = store.create("baseline-queue", {})
    folder = tmp_path / "baseline" / run.run_id
    state: Json = {
        "status": "blocked_license",
        "error": "terms not accepted",
        "results": [
            {"model": "fake/model", "status": "SKIPPED", "reason": "two failures"},
        ],
    }
    save_report(folder, state)
    record_failure(store, run.run_id, tmp_path, "shell wrapper failure")
    saved = json.loads((folder / "queue-state.json").read_text(encoding="utf-8"))
    assert saved["results"] == state["results"]
    assert saved["error"] == "terms not accepted"
    assert store.get(run.run_id).status == "FAILED"
    assert folder / "REPORT_BASELINE.md" in store.artifacts


def test_hf_gating_checked_before_any_download(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from gx.adapters.baseline_hf import BaselineHF, LicenseBlocked
    from gx.serving_env import StorageCachePaths

    class GatedClient:
        def dataset_info(self, repo_id: str) -> SimpleNamespace:
            return SimpleNamespace(sha="f" * 40)

        def list_repo_files(self, repo_id: str, *, repo_type: str, revision: str) -> list[str]:
            return []

        def model_info(
            self, repo: str, *, revision: str | None = None, files_metadata: bool = False
        ) -> SimpleNamespace:
            return SimpleNamespace(
                sha=revision or "f" * 40, gated="manual", siblings=[], card_data={}
            )

        def auth_check(self, repo_id: str, repo_type: str) -> None:
            raise PermissionError("Terms have not been accepted")

    source = BaselineHF(
        None,
        GatedClient(),
        cache_paths=StorageCachePaths.from_storage_root(tmp_path / "hf"),
        disk_margin_gb=5.0,
        disk_free_bytes=lambda _p: 50 * 1024**3,
    )
    assert source.token is False
    with pytest.raises(LicenseBlocked, match="not accepted"):
        source.resolve("fake/gated-model", "f" * 40)


def test_output_ceiling_never_truncates_large_official_answer() -> None:
    from gx.adapters.baseline import output_limit
    from gx.baseline.types import JudgeConfig

    ordinary = problem()
    large = ordinary.model_copy(update={"tests": [OfficialTest(input="", output="x" * 3794637)]})
    assert output_limit(ordinary, JudgeConfig()) == 1048576
    assert output_limit(large, JudgeConfig()) > len(large.tests[0].output.encode())


def test_unsupported_problem_kept_but_not_in_any_model_denominator(tmp_path: Path) -> None:
    deps, _, hub = services(tmp_path)
    hub.snapshot_path = setup_data(tmp_path)
    values = json.loads((hub.snapshot_path / "problems.json").read_text(encoding="utf-8"))
    values[0].update(judge_supported=False, checker_type="unsupported", judge_reason="no checker")
    (hub.snapshot_path / "problems.json").write_text(json.dumps(values), encoding="utf-8")
    response = json.dumps(
        {"approach": "sum", "idea": "add", "complexity": "O(1)", "concepts": [], "code": "AC"}
    )
    inference = FakeInference(response)
    directory, metrics = CodegenRun(deps, inference, FakeJudge()).run(
        config_file(tmp_path, "codegen")
    )
    assert inference.calls == 40
    assert metrics["requested_n"] == 40
    assert metrics["n"] == 39
    assert metrics["ac_count"] == 39
    assert metrics["judge_unsupported_count"] == 1
    assert metrics["low_n"] == 13
    row = json.loads(
        (directory / "attempt-1/artifact/attempt-1-response-00.json").read_text(encoding="utf-8")
    )
    assert row["verdict"] == "JUDGE_UNSUPPORTED"
    assert row["checker_type"] == "unsupported"
    assert row["response"] == response
    state: Json = {
        "status": "running",
        "datasets": {"source": {"judge_unsupported": {"0/A": "no checker"}}},
        "results": [
            {
                "module": "codegen",
                "model": "fake/model",
                "status": "FINISHED",
                "size": "7B",
                "quantization": "none",
                "language": "cpp",
                "run_id": "f" * 32,
                "metrics": metrics,
            }
        ],
    }
    report = render_report(state)
    assert "39/39" in report
    assert "pass@1 (x/39)" in report
    assert "0/A: no checker" in report


class OomInference(FakeInference):
    def generate(self, prompt: str, settings: Generation) -> Completion:
        self.calls += 1
        raise ModelFailure("GPU_OOM: fake CUDA out of memory")


def test_oom_records_failure_without_retry(tmp_path: Path) -> None:
    deps, store, hub = services(tmp_path)
    hub.snapshot_path = setup_data(tmp_path)
    inference = OomInference("")
    with pytest.raises(ModelFailure, match="GPU_OOM"):
        CodegenRun(deps, inference, FakeJudge()).run(config_file(tmp_path, "codegen"))
    assert inference.calls == 1
    assert next(iter(store.runs.values())).status == "FAILED"
    assert not list(tmp_path.rglob("attempt-2"))
