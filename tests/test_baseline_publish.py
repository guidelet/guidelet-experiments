import sys
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from gx.baseline.publish import main as publish_main
from gx.baseline.publish import publish_reports
from gx.baseline.queue import QueueConfig
from gx.ports import Json


class FakeGit:
    def __init__(self, root: Path, fail_push_once: bool = False) -> None:
        self.root, self.fail_push_once = root, fail_push_once
        self.head = "initial"
        self.commits: list[str] = []
        self.pushes: list[list[str]] = []

    def output(self, args: list[str], cwd: Path | None = None) -> str:
        assert cwd == self.root
        if args[1:3] == ["branch", "--show-current"]:
            return "gpu-shared-scheduling"
        if args[1] == "check-ref-format":
            return "gpu-shared-scheduling"
        if args[1] == "status":
            return (
                " M REPORT_BASELINE.md"
                if (self.root / "REPORT_BASELINE.md").read_text(encoding="utf-8") != self.head
                else ""
            )
        if args[1] == "commit":
            assert "--only" in args and args[-2:] == ["--", "REPORT_BASELINE.md"]
            self.head = (self.root / "REPORT_BASELINE.md").read_text(encoding="utf-8")
            self.commits.append(self.head)
            return "committed"
        if args[1] == "push":
            assert "--force" not in args and "--force-with-lease" not in args
            self.pushes.append(args)
            if self.fail_push_once:
                self.fail_push_once = False
                raise RuntimeError("fake network error")
            return "pushed"
        raise AssertionError(args)

    def run_unchecked(self, args: list[str], cwd: Path | None = None) -> tuple[int, str]:
        return 0, self.output(args, cwd)


def setup_reports(root: Path) -> tuple[Json, Path]:
    folder = root / "reports"
    folder.mkdir()
    (root / "REPORT_BASELINE.md").write_text("initial")
    (folder / "REPORT_BASELINE-01.md").write_text("M1 result plus Dòng cho Sheet", encoding="utf-8")
    (folder / "REPORT_BASELINE-02.md").write_text(
        "M1 + M2 results plus Dòng cho Sheet", encoding="utf-8"
    )
    (folder / "REPORT_BASELINE.md").write_text("latest waiting report", encoding="utf-8")
    state: Json = {
        "queue_run_id": "a" * 32,
        "report_branch": "gpu-shared-scheduling",
        "status": "running",
        "results": [{"priority": 1, "status": "FINISHED"}, {"priority": 2, "status": "FINISHED"}],
    }
    return state, folder


def test_each_model_report_pushed_without_source_files_or_duplicates(tmp_path: Path) -> None:
    state, reports = setup_reports(tmp_path)
    git = FakeGit(tmp_path)
    assert publish_reports(tmp_path, state, reports, "gpu-shared-scheduling", git) == [
        "model:1",
        "model:2",
    ]
    assert len(git.commits) == len(git.pushes) == 2
    assert "M1 result" in git.commits[0] and "M1 + M2" in git.commits[1]
    assert publish_reports(tmp_path, state, reports, "gpu-shared-scheduling", git) == []
    assert len(git.commits) == 2


def test_failed_push_retries_existing_commit(tmp_path: Path) -> None:
    state, reports = setup_reports(tmp_path)
    state["results"] = state["results"][:1]
    git = FakeGit(tmp_path, fail_push_once=True)
    with pytest.raises(RuntimeError, match="network"):
        publish_reports(tmp_path, state, reports, "gpu-shared-scheduling", git)
    assert publish_reports(tmp_path, state, reports, "gpu-shared-scheduling", git) == ["model:1"]
    assert len(git.commits) == 1 and len(git.pushes) == 2


def test_reports_never_push_main(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        publish_reports(tmp_path, {"report_branch": "main"}, tmp_path, "main", FakeGit(tmp_path))


def test_publish_cli_requires_explicit_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        sys, "argv", ["gx.baseline.publish", "--state", str(tmp_path / "s.json"), "--reports", str(tmp_path)]
    )
    with pytest.raises(SystemExit):
        publish_main()


def test_queue_config_requires_report_branch_and_parses_baseline_reports() -> None:
    raw = yaml.safe_load(Path("configs/baseline/queue.yaml").read_text(encoding="utf-8"))
    parsed = QueueConfig.model_validate(raw)
    assert parsed.report_branch == "baseline-reports"
    without_branch = {k: v for k, v in raw.items() if k != "report_branch"}
    with pytest.raises(ValidationError):
        QueueConfig.model_validate(without_branch)


def test_resumed_queue_publish_reports_with_inherited_finished_results(tmp_path: Path) -> None:
    """F2 regression: a resumed queue inherits FINISHED results from `previous_queue_run_id`
    whose per-model `REPORT_BASELINE-01.md` was generated in the previous run folder.
    `publish_reports` must not raise `FileNotFoundError` when publishing the resumed run.
    """
    prev_run_id = "1" * 32
    new_run_id = "2" * 32
    prev_reports = tmp_path / "runs" / "baseline" / prev_run_id
    new_reports = tmp_path / "runs" / "baseline" / new_run_id
    prev_reports.mkdir(parents=True)
    new_reports.mkdir(parents=True)
    (tmp_path / "REPORT_BASELINE.md").write_text("initial", encoding="utf-8")
    (prev_reports / "REPORT_BASELINE-01.md").write_text(
        "Model 1 report from previous run", encoding="utf-8"
    )
    (new_reports / "REPORT_BASELINE-02.md").write_text(
        "Model 1 + Model 2 report in resumed run", encoding="utf-8"
    )
    (new_reports / "REPORT_BASELINE.md").write_text("latest resumed report", encoding="utf-8")
    state: Json = {
        "queue_run_id": new_run_id,
        "previous_queue_run_id": prev_run_id,
        "report_branch": "gpu-shared-scheduling",
        "status": "completed",
        "results": [
            {"priority": 1, "status": "FINISHED", "model": "m1", "module": "codegen"},
            {"priority": 2, "status": "FINISHED", "model": "m2", "module": "codegen"},
        ],
    }
    git = FakeGit(tmp_path)
    pushed = publish_reports(tmp_path, state, new_reports, "gpu-shared-scheduling", git)
    assert "model:2" in pushed
    assert "state:completed" in pushed
