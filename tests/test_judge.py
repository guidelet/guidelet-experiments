"""Tests for the judge module: parsing, prompts, registry, resume, blackout, I/O, and contracts."""

import ast
import csv
import io
import json
import logging
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from gx.baseline.types import Completion, Generation
from gx.blackout import BlackoutGuard, JsonStateStore
from gx.composition import (
    build_judge_run,
    default_config_execution_registry,
    default_judge_rubric_registry,
)
from gx.config import classify_config, load_config
from gx.framework.models import load_model_registry
from gx.hosts import BlackoutPolicy, load_host_registry
from gx.modules.judge.adapters import (
    FileJudgeResultSink,
    FilePauseSignal,
    HumanLabelCsv,
    JsonlItemSource,
    NvidiaVramVerifier,
    find_judge_workspace,
    load_barem_v14_rubric,
)
from gx.modules.judge.cli import judge_run_status, pause_judge_run
from gx.modules.judge.engine import JudgeRun
from gx.modules.judge.models import (
    ChatMessage,
    ConfigMismatchError,
    CriterionSpec,
    CriterionVerdict,
    DuplicateItemKeyError,
    JudgeItem,
    JudgeParseError,
    JudgeVerdict,
    TemplateCandidate,
    make_scorer_id,
)
from gx.modules.judge.rubrics import BaremV14Rubric, RubricRegistry
from gx.ops import serving_plan_for_config
from gx.ports import Json
from gx.run import RunLifecycle, Services
from gx.tracking import Tracker
from gx.tracking_composite import CompositeTrackingStore
from tests.fakes import FakeClock, FakeHub, FakeRuntime, FakeSleeper, FakeStorage, FakeStore

HCM = ZoneInfo("Asia/Ho_Chi_Minh")
PROMPTS_ROOT = Path("prompts/judge")
SMOKE_FIXTURE = Path("tests/fixtures/judge/cal0_v2_smoke_5.jsonl")
SMOKE_CONFIG = Path("configs/judge/smoke_qwen3_8_27b_fp8.yaml")
QWEN_CONFIG = Path("configs/judge/qwen3_8_27b_fp8.yaml")
GEMMA_CONFIG = Path("configs/judge/gemma_4_26b_a4b.yaml")


class FakeJudgeModelClient:
    """In-memory `JudgeModelClient` fake tracking start/stop calls and generated prompts."""

    def __init__(self, responses: Sequence[str], *, fake_pid: int = 91001) -> None:
        self._responses = list(responses)
        self._fake_pid = fake_pid
        self._running = False
        self.start_calls = 0
        self.stop_calls = 0
        self.close_calls = 0
        self.calls: list[tuple[list[ChatMessage], Generation]] = []
        self.after_chat_hook: Callable[[int, FakeJudgeModelClient], None] | None = None

    @property
    def server_pid(self) -> int | None:
        return self._fake_pid if self._running else None

    def start(self) -> None:
        self.start_calls += 1
        self._running = True

    def stop(self) -> None:
        self.stop_calls += 1
        self._running = False

    def close(self) -> None:
        self.close_calls += 1
        self._running = False

    def judge_chat(self, messages: Sequence[ChatMessage], settings: Generation) -> Completion:
        idx = len(self.calls)
        self.calls.append((list(messages), settings))
        text = self._responses[idx] if idx < len(self._responses) else self._responses[-1]
        comp = Completion(
            text=text,
            tokens=45,
            seconds=0.25,
            prompt_tokens=320,
        )
        if callable(self.after_chat_hook):
            self.after_chat_hook(idx, self)
        return comp


class FakeVramVerifier:
    def __init__(self, *, polls_before_free: int = 0) -> None:
        self.polls_before_free = polls_before_free
        self.checks: list[int] = []

    def is_pid_using_vram(self, pid: int) -> bool:
        self.checks.append(pid)
        return len(self.checks) <= self.polls_before_free


def _sample_item(
    *,
    source: Literal["CODENET", "OPENR1"] = "CODENET",
    sub_id: str = "s100",
    code: str = "int fast() {\n  return 0;\n}\nint main() {\n  int a = 1;\n  return a;\n}\n",
    candidates: list[TemplateCandidate] | None = None,
    statement: str = "Read n and output result.",
    eval_sets: list[str] | None = None,
) -> JudgeItem:
    return JudgeItem(
        bundle_version="v1",
        source=source,
        source_submission_id=sub_id,
        problem_id="p02258",
        language="CPP",
        code=code,
        code_hash="h" * 64,
        statement=statement,
        template_candidates=(
            [TemplateCandidate(start=1, end=3, reason="I/O helper")]
            if candidates is None
            else candidates
        ),
        eval_sets=["CAL-0-v2"] if eval_sets is None else eval_sets,
    )


def _valid_verdict_json(
    *,
    b1_level: int | None = 3,
    b1_na: str | None = None,
    b1_ev: list[int] | None = None,
    b2_level: int = 3,
    b2_ev: list[int] | None = None,
    b3_level: int = 3,
    b3_ev: list[int] | None = None,
    ignored: list[int] | None = None,
    questions: list[str] | None = None,
) -> str:
    payload = {
        "B1": {
            "level": b1_level,
            "na_reason": b1_na,
            "evidence_lines": [] if b1_ev is None else b1_ev,
            "rationale": "B1 ok",
        },
        "B2": {
            "level": b2_level,
            "evidence_lines": [] if b2_ev is None else b2_ev,
            "rationale": "B2 ok",
        },
        "B3": {
            "level": b3_level,
            "evidence_lines": [] if b3_ev is None else b3_ev,
            "rationale": "B3 ok",
        },
        "template_lines_ignored": [1, 2, 3] if ignored is None else ignored,
        "questions": [] if questions is None else questions,
    }
    return json.dumps(payload, ensure_ascii=False)


def _make_services(
    root: Path, *, now: datetime | None = None, use_composite: bool = True
) -> tuple[Services, FakeStore, FakeClock, FakeSleeper]:
    base_store = FakeStore()
    clock = FakeClock(now or datetime(2026, 11, 19, 14, 0, 0, tzinfo=HCM))
    sleeper = FakeSleeper(clock)
    store = (
        CompositeTrackingStore(base_store, clock=clock)
        if use_composite
        else base_store
    )
    hub = FakeHub()

    def tracking(module: str, run_id: str | None = None) -> Tracker:
        return Tracker(module, store, run_id)

    svc = Services(
        tracking=tracking,
        store=store,
        hub=hub,
        storage=FakeStorage(),
        runtime=FakeRuntime(dirty=False),
        root=root,
        runs=root / "runs",
        clock=clock,
        sleeper=sleeper,
    )
    return svc, base_store, clock, sleeper


def _write_test_judge_config(
    path: Path,
    items_path: Path,
    *,
    structured_output: bool = True,
    max_parse_retries: int = 2,
    temperature: float = 0.0,
    seed: int = 42,
) -> Path:
    cfg = load_config(SMOKE_CONFIG).model_dump()
    cfg["tracking"] = {"publish": False, "tensorboard": False, "hf_sync": False}
    cfg["dataset"] = {"source": "bundle", "path": str(items_path)}
    cfg["judge"]["items_path"] = str(items_path)
    cfg["judge"]["structured_output"] = structured_output
    cfg["judge"]["max_parse_retries"] = max_parse_retries
    cfg["judge"]["generation"]["temperature"] = temperature
    cfg["judge"]["generation"]["seed"] = seed
    import yaml

    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


def _write_items_jsonl(path: Path, items: Sequence[JudgeItem]) -> Path:
    lines = [item.model_dump_json() for item in items]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Parse & Schema validation tests (Requirement 9)
# ---------------------------------------------------------------------------
def test_barem_parse_valid_and_na_verdicts() -> None:
    rubric = load_barem_v14_rubric(PROMPTS_ROOT)
    item = _sample_item()

    raw_ok = _valid_verdict_json(
        b1_level=2, b1_ev=[4, 5], b2_level=4, b3_level=3, ignored=[1, 2, 3], questions=["check?"]
    )
    verdict = rubric.parse(raw_ok, item)
    assert verdict.rubric_id == "barem-v1.4"
    assert verdict.criteria["B1"].level == 2
    assert verdict.criteria["B1"].evidence_lines == [4, 5]
    assert verdict.criteria["B2"].level == 4
    assert verdict.template_lines_ignored == [1, 2, 3]
    assert verdict.questions == ["check?"]

    raw_na = _valid_verdict_json(
        b1_level=None, b1_na="NOT_APPLICABLE_BY_RUBRIC", b1_ev=[], b2_level=3, b3_level=3
    )
    na_verdict = rubric.parse(raw_na, item)
    assert na_verdict.criteria["B1"].level is None
    assert na_verdict.criteria["B1"].na_reason == "NOT_APPLICABLE_BY_RUBRIC"


@pytest.mark.parametrize(
    "bad_raw_factory",
    [
        lambda: json.dumps({"B1": {"level": 3, "na_reason": None, "evidence_lines": [], "rationale": "x"}, "B3": {"level": 3, "evidence_lines": [], "rationale": "x"}, "template_lines_ignored": [], "questions": []}),
        lambda: json.dumps({"B1": {"level": 3, "na_reason": None, "evidence_lines": [], "rationale": "x"}, "B2": {"level": None, "evidence_lines": [], "rationale": "x"}, "B3": {"level": 3, "evidence_lines": [], "rationale": "x"}, "template_lines_ignored": [], "questions": []}),
        lambda: _valid_verdict_json(b1_level=None, b1_na=None),
        lambda: _valid_verdict_json(b1_level=3, b1_na="NOT_APPLICABLE_BY_RUBRIC"),
        lambda: _valid_verdict_json(b2_level=2, b2_ev=[]),
        lambda: _valid_verdict_json(b1_level=1, b1_ev=[]),
        lambda: _valid_verdict_json(b2_level=2, b2_ev=[2], ignored=[1, 2, 3]),
        lambda: _valid_verdict_json(ignored=[5]),
        lambda: _valid_verdict_json(b3_level=2, b3_ev=[0]),
        lambda: _valid_verdict_json(b3_level=2, b3_ev=[99]),
        lambda: "```json\n" + _valid_verdict_json() + "\n```",
        lambda: "not json at all",
        lambda: _valid_verdict_json().replace('"level": 3', '"level": true', 1),
    ],
    ids=[
        "missing-b2",
        "b2-null",
        "b1-null-without-na-reason",
        "b1-scored-with-na-reason",
        "b2-level2-no-evidence",
        "b1-level1-no-evidence",
        "evidence-in-template-ignored",
        "ignored-outside-candidates",
        "evidence-line-zero",
        "evidence-line-over-max",
        "markdown-fenced-no-silent-fix",
        "non-json",
        "bool-as-int-rejected",
    ],
)
def test_barem_parse_rejects_invalid_outputs_without_repair(bad_raw_factory: object) -> None:
    assert callable(bad_raw_factory)
    raw = str(bad_raw_factory())
    rubric = load_barem_v14_rubric(PROMPTS_ROOT)
    item = _sample_item()
    with pytest.raises(JudgeParseError) as exc_info:
        rubric.parse(raw, item)
    assert exc_info.value.raw_output == raw


# ---------------------------------------------------------------------------
# Prompt formatting, B4 exclusion & hash stability (Requirement 9)
# ---------------------------------------------------------------------------
def test_barem_prompt_numbering_candidates_no_b4_and_stable_hash() -> None:
    rubric = load_barem_v14_rubric(PROMPTS_ROOT)
    rubric_again = load_barem_v14_rubric(PROMPTS_ROOT)
    assert rubric.prompt_hash() == rubric_again.prompt_hash()

    item = _sample_item(statement="")
    messages = rubric.build_messages(item)
    assert [m.role for m in messages] == ["system", "user"]
    sys_msg, usr_msg = messages[0].content, messages[1].content

    assert "## Template thi đấu" in sys_msg
    assert "## B1." in sys_msg
    assert "## B2." in sys_msg
    assert "## B3." in sys_msg
    assert "## Bảng tra ký hiệu đề" in sys_msg
    assert "B4" not in sys_msg
    assert "NO_TEST_DATA" not in sys_msg

    assert "1: int fast() {" in usr_msg
    assert "6:   return a;" in usr_msg
    assert "candidate" in usr_msg
    assert "1..3" in usr_msg
    assert "I/O helper" in usr_msg

    edited = BaremV14Rubric(
        (PROMPTS_ROOT / "barem-v1.4/rubric.md").read_text(encoding="utf-8"),
        (PROMPTS_ROOT / "barem-v1.4/system_instructions.txt").read_text(encoding="utf-8") + "\n ",
        (PROMPTS_ROOT / "barem-v1.4/user_template.txt").read_text(encoding="utf-8"),
    )
    assert edited.prompt_hash() != rubric.prompt_hash()


# ---------------------------------------------------------------------------
# Resume, Pause, Retry, Output fields & Composite tracking (Requirement 9)
# ---------------------------------------------------------------------------
def test_resume_skips_ok_items_handles_pause_and_rejects_config_change(tmp_path: Path) -> None:
    items = [_sample_item(sub_id=f"s{i}", candidates=[]) for i in range(1, 6)]
    bundle = _write_items_jsonl(tmp_path / "bundle.jsonl", items)
    cfg_path = _write_test_judge_config(tmp_path / "judge.yaml", bundle)
    svc, store, _, _ = _make_services(tmp_path)

    client1 = FakeJudgeModelClient([_valid_verdict_json(ignored=[]) for _ in range(5)], fake_pid=4242)

    def _request_pause_after_two(idx: int, _c: FakeJudgeModelClient) -> None:
        if idx == 1:
            judge_root = svc.runs / "judge"
            run_dirs = [p for p in judge_root.iterdir() if p.is_dir()]
            assert len(run_dirs) == 1
            FilePauseSignal(run_dirs[0] / "pause.request").request()

    client1.after_chat_hook = _request_pause_after_two
    vram_verifier = FakeVramVerifier(polls_before_free=1)
    runner1 = build_judge_run(
        cfg_path,
        services=svc,
        items_path=bundle,
        model_client=client1,
        vram_verifier=vram_verifier,
        prompts_root=PROMPTS_ROOT,
    )
    dir1, metrics1 = runner1.run(cfg_path)
    assert len(client1.calls) == 2
    assert client1.stop_calls == 1
    assert client1.server_pid is None
    assert vram_verifier.checks == [4242, 4242]
    assert metrics1["paused"] == 1.0
    assert metrics1["ok_count"] == 2.0
    assert store.get(store.list_runs()[0].run_id).tags["pause_state"] == "paused"

    status1 = judge_run_status(store.list_runs()[0].run_id, svc.runs)
    assert status1["state"] == "PAUSED"
    assert status1["vram_released"] is True
    assert status1["ok_count"] == 2

    # Changed config must be rejected before starting vLLM on resume
    changed_cfg = _write_test_judge_config(tmp_path / "judge_changed.yaml", bundle, seed=99)
    client_bad = FakeJudgeModelClient([_valid_verdict_json(ignored=[])])
    runner_bad = build_judge_run(
        changed_cfg,
        services=svc,
        items_path=bundle,
        resume_dir=dir1,
        model_client=client_bad,
        vram_verifier=FakeVramVerifier(),
        prompts_root=PROMPTS_ROOT,
    )
    with pytest.raises(ConfigMismatchError):
        runner_bad.run(changed_cfg)
    assert client_bad.start_calls == 0

    # Resume with exact config skips ok items (s1, s2) and completes s3..s5
    client2 = FakeJudgeModelClient([_valid_verdict_json(ignored=[]) for _ in range(5)], fake_pid=5252)
    runner2 = build_judge_run(
        cfg_path,
        services=svc,
        items_path=bundle,
        resume_dir=dir1,
        model_client=client2,
        vram_verifier=FakeVramVerifier(),
        prompts_root=PROMPTS_ROOT,
    )
    dir2, metrics2 = runner2.run(cfg_path)
    assert dir2 != dir1
    assert len(client2.calls) == 3
    assert metrics2["ok_count"] == 5.0
    assert metrics2["pending_count"] == 0.0
    assert metrics2["paused"] == 0.0

    verdicts = FileJudgeResultSink(dir1 / "verdicts.jsonl").read_all()
    assert [v.source_submission_id for v in verdicts] == ["s1", "s2", "s3", "s4", "s5"]
    first = verdicts[0]
    assert first.scorer_id == make_scorer_id(
        "Qwen/Qwen3.8-27B-FP8", "c3a462cc3d38cf351f3b26cbd763469eeb74ef81"
    )
    assert first.rubric_id == "barem-v1.4"
    assert first.prompt_version == "barem-v1.4"
    assert first.serving_mode == "fp8 (vllm)"
    assert first.prompt_tokens == 320
    assert first.completion_tokens == 45
    assert first.judged_at.endswith("+00:00") or first.judged_at.endswith("Z")
    assert client2.calls[0][1].response_format is not None
    assert client2.calls[0][1].response_format["type"] == "json_schema"


def test_parse_retries_and_retry_failed_on_resume(tmp_path: Path) -> None:
    items = [_sample_item(sub_id="s1", candidates=[]), _sample_item(sub_id="s2", candidates=[])]
    bundle = _write_items_jsonl(tmp_path / "bundle.jsonl", items)
    cfg_path = _write_test_judge_config(
        tmp_path / "judge.yaml", bundle, structured_output=False, max_parse_retries=1
    )
    svc, _, _, _ = _make_services(tmp_path, use_composite=False)

    # s1: bad then ok (succeeds on attempt 2); s2: bad twice -> failed
    client1 = FakeJudgeModelClient(["bad json", _valid_verdict_json(ignored=[]), "bad1", "bad2"])
    runner1 = build_judge_run(
        cfg_path,
        services=svc,
        items_path=bundle,
        model_client=client1,
        vram_verifier=FakeVramVerifier(),
        prompts_root=PROMPTS_ROOT,
    )
    dir1, metrics1 = runner1.run(cfg_path)
    assert client1.calls[0][1].response_format is None
    assert client1.calls[0][1].seed == 42
    assert client1.calls[1][1].seed == 43
    assert metrics1["ok_count"] == 1.0
    assert metrics1["failed_count"] == 1.0

    # Default resume skips both ok and failed
    client_skip = FakeJudgeModelClient([_valid_verdict_json(ignored=[])])
    runner_skip = build_judge_run(
        cfg_path,
        services=svc,
        items_path=bundle,
        resume_dir=dir1,
        retry_failed=False,
        model_client=client_skip,
        vram_verifier=FakeVramVerifier(),
        prompts_root=PROMPTS_ROOT,
    )
    _, metrics_skip = runner_skip.run(cfg_path)
    assert len(client_skip.calls) == 0
    assert client_skip.start_calls == 0
    assert metrics_skip["failed_count"] == 1.0

    # --retry-failed re-runs only failed s2 and appends result to JSONL
    client_retry = FakeJudgeModelClient([_valid_verdict_json(ignored=[])])
    runner_retry = build_judge_run(
        cfg_path,
        services=svc,
        items_path=bundle,
        resume_dir=dir1,
        retry_failed=True,
        model_client=client_retry,
        vram_verifier=FakeVramVerifier(),
        prompts_root=PROMPTS_ROOT,
    )
    _, metrics_retry = runner_retry.run(cfg_path)
    assert len(client_retry.calls) == 1
    assert metrics_retry["ok_count"] == 2.0
    assert metrics_retry["failed_count"] == 0.0
    all_rows = FileJudgeResultSink(dir1 / "verdicts.jsonl").read_all()
    assert len(all_rows) == 3
    assert all_rows[1].status == "failed" and all_rows[1].raw_output == "bad2"
    assert all_rows[2].status == "ok" and all_rows[2].source_submission_id == "s2"


def test_pause_command_helper_waits_and_confirms_vram_released(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    ws = runs_dir / "judge" / "20261119_judge-test_aaaaaa"
    ws.mkdir(parents=True)
    run_id = "1" * 32
    JsonStateStore(ws / "judge_state.json").save_state(
        {
            "run_id": run_id,
            "latest_mlflow_run_id": run_id,
            "workspace_dir": str(ws),
            "state": "RUNNING",
            "vllm_pid": 7777,
            "vram_released": False,
        }
    )
    clock = FakeClock(datetime(2026, 11, 19, 15, 0, 0, tzinfo=HCM))

    class TransitioningSleeper(FakeSleeper):
        def sleep(self, seconds: float) -> None:
            super().sleep(seconds)
            if len(self.calls) == 2:
                assert FilePauseSignal(ws / "pause.request").is_requested()
                JsonStateStore(ws / "judge_state.json").save_state(
                    {
                        "run_id": run_id,
                        "latest_mlflow_run_id": run_id,
                        "workspace_dir": str(ws),
                        "state": "PAUSED",
                        "pause_reason": "user_pause",
                        "vllm_pid": None,
                        "vram_released": True,
                    }
                )

    verifier = FakeVramVerifier(polls_before_free=0)
    res = pause_judge_run(
        run_id,
        runs_dir,
        wait=True,
        timeout_seconds=10.0,
        poll_seconds=0.5,
        clock=clock,
        sleeper=TransitioningSleeper(clock),
        vram_verifier=verifier,
    )
    assert res["state"] == "PAUSED"
    assert res["vram_released"] is True
    assert res["released_pid"] == 7777
    assert verifier.checks == [7777]
    assert find_judge_workspace(runs_dir, run_id) == ws


# ---------------------------------------------------------------------------
# Blackout guard tests (Requirement 9)
# ---------------------------------------------------------------------------
def test_blackout_0540_margin_30_stops_before_taking_new_item(tmp_path: Path) -> None:
    items = [_sample_item(sub_id="s1", candidates=[]), _sample_item(sub_id="s2", candidates=[])]
    bundle = _write_items_jsonl(tmp_path / "bundle.jsonl", items)
    cfg_path = _write_test_judge_config(tmp_path / "judge.yaml", bundle)
    now_0540 = datetime(2026, 11, 19, 5, 40, 0, tzinfo=HCM)
    svc, store, _, _ = _make_services(tmp_path, now=now_0540)

    client = FakeJudgeModelClient([_valid_verdict_json(ignored=[])])
    runner = build_judge_run(
        cfg_path,
        services=svc,
        items_path=bundle,
        model_client=client,
        vram_verifier=FakeVramVerifier(),
        prompts_root=PROMPTS_ROOT,
    )
    directory, metrics = runner.run(cfg_path)
    assert len(client.calls) == 0
    assert client.start_calls == 0
    assert metrics["paused"] == 1.0
    assert metrics["pending_count"] == 2.0
    state = JsonStateStore(directory / "judge_state.json").load_state()
    assert state["state"] == "PAUSED"
    assert state["pause_reason"] == "blackout"
    assert str(state["paused_until"]).startswith("2026-11-19T12:00:00")
    run_tags = store.list_runs()[0].tags
    assert run_tags["pause_state"] == "paused"
    assert run_tags["pause_reason"] == "blackout"


def test_blackout_mid_run_stops_after_current_item_and_releases_vram(tmp_path: Path) -> None:
    items = [_sample_item(sub_id="s1", candidates=[]), _sample_item(sub_id="s2", candidates=[])]
    bundle = _write_items_jsonl(tmp_path / "bundle.jsonl", items)
    cfg_path = _write_test_judge_config(tmp_path / "judge.yaml", bundle)
    svc, _, clock, _ = _make_services(tmp_path, now=datetime(2026, 11, 19, 5, 25, 0, tzinfo=HCM))

    client = FakeJudgeModelClient([_valid_verdict_json(ignored=[])], fake_pid=8888)
    client.after_chat_hook = lambda _i, _c: clock.set(datetime(2026, 11, 19, 5, 35, 0, tzinfo=HCM))
    verifier = FakeVramVerifier()
    runner = build_judge_run(
        cfg_path,
        services=svc,
        items_path=bundle,
        model_client=client,
        vram_verifier=verifier,
        prompts_root=PROMPTS_ROOT,
    )
    directory, metrics = runner.run(cfg_path)
    assert len(client.calls) == 1
    assert client.stop_calls == 1
    assert verifier.checks == [8888]
    assert metrics["paused"] == 1.0
    assert metrics["ok_count"] == 1.0
    assert metrics["pending_count"] == 1.0
    assert JsonStateStore(directory / "judge_state.json").load_state()["pause_reason"] == "blackout"


# ---------------------------------------------------------------------------
# Rubric Registry extensibility test (Requirement 9)
# ---------------------------------------------------------------------------
class _FakeSecondRubric:
    rubric_id = "fake-alt-v1"
    prompt_version = "barem-v1.4"
    criteria = (
        CriterionSpec(
            criterion_id="X1",
            valid_levels=(1, 2),
            nullable=False,
            na_reasons=(),
            evidence_required_levels=(1,),
        ),
    )

    def json_schema(self) -> Json | None:
        return None

    def prompt_hash(self) -> str:
        return "f" * 64

    def build_messages(self, item: JudgeItem) -> list[ChatMessage]:
        return [ChatMessage(role="user", content=f"rate:{item.unit_id}")]

    def parse(self, raw: str, item: JudgeItem) -> JudgeVerdict:
        return JudgeVerdict(
            rubric_id=self.rubric_id,
            criteria={
                "X1": CriterionVerdict(
                    level=int(raw.strip()), na_reason=None, evidence_lines=[], rationale="ok"
                )
            },
            template_lines_ignored=[],
            questions=[],
        )


def test_rubric_registry_registers_second_strategy_without_modifying_existing_code(
    tmp_path: Path,
) -> None:
    reg: RubricRegistry = default_judge_rubric_registry(PROMPTS_ROOT)
    assert reg.names() == ["barem-v1.4"]
    reg.register_rubric(_FakeSecondRubric())
    assert reg.names() == ["barem-v1.4", "fake-alt-v1"]

    items = [_sample_item(sub_id="s1", candidates=[])]
    bundle = _write_items_jsonl(tmp_path / "bundle.jsonl", items)
    cfg_path = _write_test_judge_config(tmp_path / "judge.yaml", bundle)
    import yaml

    raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw_cfg["judge"]["rubric_id"] = "fake-alt-v1"
    cfg_path.write_text(yaml.safe_dump(raw_cfg, sort_keys=False), encoding="utf-8")

    svc, _, _, _ = _make_services(tmp_path)
    runner = build_judge_run(
        cfg_path,
        services=svc,
        items_path=bundle,
        rubric_registry=reg,
        model_client=FakeJudgeModelClient(["2"]),
        vram_verifier=FakeVramVerifier(),
        prompts_root=PROMPTS_ROOT,
    )
    directory, metrics = runner.run(cfg_path)
    assert metrics["ok_count"] == 1.0
    out = FileJudgeResultSink(directory / "verdicts.jsonl").read_all()
    assert out[0].rubric_id == "fake-alt-v1"
    assert out[0].verdict is not None
    assert out[0].verdict.criteria["X1"].level == 2


# ---------------------------------------------------------------------------
# Item source & HumanLabelCsv tests (Requirement 9)
# ---------------------------------------------------------------------------
def test_jsonl_item_source_rejects_duplicate_keys_and_bad_language(tmp_path: Path) -> None:
    item1 = _sample_item(sub_id="dup1", eval_sets=["CAL-0-v2"])
    item2 = _sample_item(sub_id="dup1", eval_sets=["OTHER"])
    dup_file = _write_items_jsonl(tmp_path / "dup.jsonl", [item1, item2])
    with pytest.raises(DuplicateItemKeyError):
        JsonlItemSource(dup_file).load_items(eval_sets=["CAL-0-v2"], limit=1)

    bad_row = json.loads(item1.model_dump_json())
    bad_row["language"] = "RUST"
    bad_file = tmp_path / "bad_lang.jsonl"
    bad_file.write_text(json.dumps(bad_row) + "\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        JsonlItemSource(bad_file).load_items()


def test_smoke_fixture_loads_five_cal0_v2_items_only() -> None:
    items = JsonlItemSource(SMOKE_FIXTURE).load_items(eval_sets=["CAL-0-v2"])
    assert len(items) == 5
    assert {item.language for item in items} == {"CPP", "JAVA", "PYTHON"}
    assert {item.source for item in items} == {"CODENET", "OPENR1"}
    assert all("CAL-C" not in eval_set for item in items for eval_set in item.eval_sets)


def test_human_label_csv_filters_v14_counts_and_logs_skipped(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from gx.modules.judge.adapters import REQUIRED_HUMAN_CSV_COLUMNS

    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(REQUIRED_HUMAN_CSV_COLUMNS))
    writer.writeheader()
    writer.writerow(
        {
            "sourceSubmissionId": "s1",
            "source": "CODENET",
            "evalSet": "CAL-C-v1",
            "raterId": "hau",
            "rubricVersion": "v1.4",
            "B1_level": "",
            "B1_naReason": "NOT_APPLICABLE_BY_RUBRIC",
            "B2_level": "3",
            "B3_level": "4",
            "B1_evidence": "",
            "B2_evidence": "",
            "B3_evidence": "1..3,7",
            "round": "1",
        }
    )
    writer.writerow(
        {
            "sourceSubmissionId": "s2",
            "source": "CODEFORCES",
            "evalSet": "CAL-C-v1",
            "raterId": "khoi",
            "rubricVersion": "barem-v1.4",
            "B1_level": "2",
            "B1_naReason": "",
            "B2_level": "2",
            "B3_level": "3",
            "B1_evidence": "4..6",
            "B2_evidence": "8",
            "B3_evidence": "",
            "round": "2",
        }
    )
    writer.writerow(
        {
            "sourceSubmissionId": "s_old",
            "source": "CODENET",
            "evalSet": "CAL-0-v2",
            "raterId": "hau",
            "rubricVersion": "v1.3",
            "B1_level": "3",
            "B1_naReason": "",
            "B2_level": "3",
            "B3_level": "3",
            "B1_evidence": "",
            "B2_evidence": "",
            "B3_evidence": "",
            "round": "",
        }
    )
    csv_path = tmp_path / "export.csv"
    csv_path.write_bytes(buf.getvalue().encode("utf-8-sig"))

    with caplog.at_level(logging.INFO, logger="gx.modules.judge.adapters"):
        loaded = HumanLabelCsv(csv_path).load_labels()

    assert len(loaded.records) == 2
    assert loaded.skipped_other_rubric_count == 1
    assert loaded.skipped_rubric_versions == {"v1.3": 1}
    assert loaded.records[0].b1_level is None
    assert loaded.records[0].b3_evidence == [1, 2, 3, 7]
    assert loaded.records[1].canonical_source == "OPENR1"
    assert loaded.records[1].round == 2
    assert "skipped 1 non-v1.4 rows" in caplog.text


# ---------------------------------------------------------------------------
# Configs, Strategy, VRAM verifier, & AST Domain Isolation
# ---------------------------------------------------------------------------
def test_judge_configs_and_model_registry_validate() -> None:
    models = load_model_registry("configs/models.yaml")
    for cfg_path in (QWEN_CONFIG, GEMMA_CONFIG, SMOKE_CONFIG):
        cfg = load_config(cfg_path)
        assert cfg.kind == "judge"
        assert cfg.module == "judge"
        assert cfg.model is not None and cfg.judge is not None
        assert cfg.model.repo in models
        entry = models.get(cfg.model.repo)
        assert entry.revision == cfg.model.revision
        assert entry.quantization == cfg.judge.quantization
        assert classify_config(cfg_path) == "judge"
        plan = serving_plan_for_config(cfg_path)
        assert plan.requires_serving is True
        assert plan.cache_paths is not None
        assert "judge" in default_config_execution_registry()


def test_nvidia_vram_verifier_checks_session_pids() -> None:
    class FakeCmds:
        def __init__(self, smi_out: str, ps_out: str) -> None:
            self.smi_out = smi_out
            self.ps_out = ps_out

        def output(self, args: list[str], cwd: Path | None = None) -> str:
            return self.smi_out

        def run_unchecked(self, args: list[str], cwd: Path | None = None) -> tuple[int, str]:
            return 0, self.ps_out

    busy = NvidiaVramVerifier(FakeCmds("1234, 24500\n", "100\n1234\n"), is_windows=False)
    assert busy.is_pid_using_vram(100) is True
    free = NvidiaVramVerifier(FakeCmds("9999, 24500\n", "100\n1234\n"), is_windows=False)
    assert free.is_pid_using_vram(100) is False


def test_judge_domain_modules_have_no_forbidden_imports_or_file_io() -> None:
    forbidden_modules = {
        "vllm",
        "urllib",
        "http",
        "requests",
        "csv",
        "yaml",
        "subprocess",
        "gx.adapters",
    }
    domain_files = [
        Path("src/gx/modules/judge/models.py"),
        Path("src/gx/modules/judge/ports.py"),
        Path("src/gx/modules/judge/rubrics.py"),
        Path("src/gx/modules/judge/engine.py"),
    ]
    for path in domain_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_modules
                    assert not alias.name.startswith("gx.adapters")
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_modules
                assert not node.module.startswith("gx.adapters")
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "open"

    assert set(JudgeRun.__dict__.keys()) & {"run", "_prepare_metadata", "_execute_work", "_record_catalog"} == set()
    assert issubclass(JudgeRun, RunLifecycle)

    for py_file in sorted(Path("src/gx/modules/judge").rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                assert node.end_lineno is not None
                assert (node.end_lineno - node.lineno + 1) <= 60, f"{py_file}:{node.name}"


def test_gx_judge_cli_subcommands_wire_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from gx import composition
    from gx.modules.judge.cli import main

    recorded: list[tuple[str, object]] = []

    def fake_run(
        config_path: Path,
        items_path: Path,
        *,
        eval_sets: Sequence[str] = (),
        limit: int | None = None,
        allow_dirty: bool = False,
        mlflow_run_id: str | None = None,
    ) -> tuple[Path, dict[str, float]]:
        recorded.append(("run", (config_path, items_path, tuple(eval_sets), limit, allow_dirty)))
        return tmp_path / "r1", {"ok_count": 2.0}

    def fake_pause(
        run_id: str,
        runs_dir: Path,
        *,
        wait: bool = True,
        timeout_seconds: float = 120.0,
    ) -> Json:
        recorded.append(("pause", (run_id, runs_dir, wait, timeout_seconds)))
        return {"run_id": run_id, "state": "PAUSED", "vram_released": True}

    def fake_resume(
        run_id: str,
        runs_dir: Path,
        *,
        config_path: Path | None = None,
        retry_failed: bool = False,
        allow_dirty: bool = False,
        mlflow_run_id: str | None = None,
    ) -> tuple[Path, dict[str, float]]:
        recorded.append(("resume", (run_id, runs_dir, config_path, retry_failed, allow_dirty)))
        return tmp_path / "r2", {"ok_count": 5.0}

    def fake_status(run_id: str, runs_dir: Path) -> Json:
        recorded.append(("status", (run_id, runs_dir)))
        return {"run_id": run_id, "state": "FINISHED", "ok_count": 5}

    monkeypatch.setattr(composition, "wire_judge_run", fake_run)
    monkeypatch.setattr(composition, "wire_judge_pause", fake_pause)
    monkeypatch.setattr(composition, "wire_judge_resume", fake_resume)
    monkeypatch.setattr(composition, "wire_judge_status", fake_status)

    assert (
        main(
            [
                "run",
                "--config",
                str(SMOKE_CONFIG),
                "--items",
                str(SMOKE_FIXTURE),
                "--sets",
                "CAL-0-v2,CAL-0-v1",
                "--limit",
                "5",
            ]
        )
        == 0
    )
    assert main(["pause", "--run", "abc123", "--runs-dir", str(tmp_path)]) == 0
    assert main(["resume", "--run", "abc123", "--runs-dir", str(tmp_path), "--retry-failed"]) == 0
    assert main(["status", "--run", "abc123", "--runs-dir", str(tmp_path)]) == 0
    assert [name for name, _ in recorded] == ["run", "pause", "resume", "status"]
    assert recorded[0][1] == (SMOKE_CONFIG, SMOKE_FIXTURE, ("CAL-0-v2", "CAL-0-v1"), 5, False)
    assert "PAUSED" in capsys.readouterr().out


@pytest.mark.gpu
def test_judge_smoke_a6000_pause_resume(tmp_path: Path) -> None:
    """GPU smoke test on A6000 (deferred until post-merge dispatch via run-experiment.yml)."""
    cfg = load_config(SMOKE_CONFIG)
    items = JsonlItemSource(SMOKE_FIXTURE).load_items(eval_sets=["CAL-0-v2"], limit=5)
    assert cfg.judge is not None and len(items) == 5
    reg = load_host_registry()
    guard = BlackoutGuard(
        reg.get(cfg.judge.host),
        BlackoutPolicy(reg),
        FakeClock(datetime(2026, 11, 19, 14, 0, 0, tzinfo=HCM)),
        FakeSleeper(),
    )
    assert not guard.should_pause()
    runner = build_judge_run(SMOKE_CONFIG, items_path=SMOKE_FIXTURE, eval_sets=("CAL-0-v2",), limit=5)
    directory, metrics = runner.run(SMOKE_CONFIG)
    assert metrics["ok_count"] == 5.0
    assert (directory / "verdicts.jsonl").is_file()
