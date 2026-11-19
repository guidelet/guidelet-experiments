"""Pure domain orchestration for the judge module (`JudgeRun` extends `RunLifecycle`)."""

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from gx.blackout import BlackoutGuard
from gx.config import ExperimentConfig, JudgeSettings
from gx.hosts import HostSpec
from gx.modules.judge.models import (
    ConfigMismatchError,
    JudgeItem,
    JudgeOutputRecord,
    JudgeParseError,
    JudgeVerdict,
    make_scorer_id,
)
from gx.modules.judge.ports import (
    JudgeItemSource,
    JudgeModelClient,
    JudgeResultSink,
    PauseSignal,
    Rubric,
    VramVerifier,
)
from gx.modules.judge.rubrics import RubricRegistry
from gx.ports import Json, Metrics, ResumableState, Tracking
from gx.run import RunLifecycle, Services


@dataclass(frozen=True)
class JudgeRunStats:
    """In-run counters aggregated into `judge_summary.json` and MLflow metrics."""

    total_items: int
    processed_this_run: int
    paused: bool
    pause_reason: str | None
    paused_until: str | None
    vram_released: bool


@dataclass(frozen=True)
class _RunContext:
    config: ExperimentConfig
    rubric: Rubric
    config_hash: str
    workspace_dir: Path
    origin_run_id: str
    tracker: Tracking
    total_items: int
    latest: dict[tuple[str, str], JudgeOutputRecord]
    sink: JudgeResultSink
    state_store: ResumableState
    pause_signal: PauseSignal


def compute_judge_config_hash(
    config: ExperimentConfig,
    rubric: Rubric,
    *,
    eval_sets: Sequence[str],
    limit: int | None,
) -> str:
    """Compute canonical SHA-256 over resolved model, rubric/prompt, and sampling config."""
    assert config.model is not None and config.judge is not None
    judge = config.judge
    payload: Json = {
        "model_id": config.model.repo,
        "revision": config.model.revision,
        "rubric_id": rubric.rubric_id,
        "prompt_version": rubric.prompt_version,
        "prompt_hash": rubric.prompt_hash(),
        "serving_mode": judge.serving_mode,
        "quantization": judge.quantization,
        "dtype": judge.dtype,
        "base_model": judge.base_model.model_dump() if judge.base_model is not None else None,
        "serving": dict(judge.serving),
        "generation": judge.generation.model_dump(exclude={"messages", "response_format"}),
        "structured_output": judge.structured_output,
        "max_parse_retries": judge.max_parse_retries,
        "host": judge.host,
        "eval_sets": list(eval_sets),
        "limit": limit,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _next_allowed_after_stop(guard: BlackoutGuard, now: datetime) -> str:
    dl = guard.policy.deadline(guard.host, now)
    local_now = now.astimezone(ZoneInfo(guard.host.timezone))
    probe = max(local_now, dl) if dl is not None else local_now
    return guard.policy.next_allowed(guard.host, probe).isoformat()


def _response_format_for_rubric(rubric: Rubric, enabled: bool) -> Json | None:
    if not enabled:
        return None
    schema = rubric.json_schema()
    if schema is None:
        return None
    safe_name = rubric.rubric_id.replace("-", "_").replace(".", "_")
    return {
        "type": "json_schema",
        "json_schema": {"name": f"judge_{safe_name}", "strict": True, "schema": schema},
    }


def _build_output_record(
    item: JudgeItem,
    rubric: Rubric,
    config: ExperimentConfig,
    run_id: str,
    *,
    used_seed: int,
    verdict: JudgeVerdict | None,
    raw_output: str,
    error: str | None,
    attempts: int,
    prompt_tokens: int,
    completion_tokens: int,
    latency_seconds: float,
    now_iso: str,
) -> JudgeOutputRecord:
    assert config.model is not None and config.judge is not None
    judge: JudgeSettings = config.judge
    return JudgeOutputRecord(
        source=item.source,
        source_submission_id=item.source_submission_id,
        problem_id=item.problem_id,
        language=item.language,
        eval_sets=list(item.eval_sets),
        scorer_id=make_scorer_id(config.model.repo, config.model.revision),
        rubric_id=rubric.rubric_id,
        prompt_version=rubric.prompt_version,
        prompt_hash=rubric.prompt_hash(),
        model_id=config.model.repo,
        revision=config.model.revision,
        serving_mode=judge.serving_mode,
        generation_params=judge.generation.model_dump(exclude={"messages", "response_format"}),
        seed=used_seed,
        structured_output=judge.structured_output,
        run_id=run_id,
        bundle_version=item.bundle_version,
        code_hash=item.code_hash,
        status="ok" if verdict is not None else "failed",
        verdict=verdict,
        raw_output=raw_output,
        error=error,
        attempts=attempts,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_seconds=latency_seconds,
        judged_at=now_iso,
    )


def _judge_single_item(
    item: JudgeItem,
    rubric: Rubric,
    model_client: JudgeModelClient,
    config: ExperimentConfig,
    run_id: str,
    now_iso: str,
) -> JudgeOutputRecord:
    assert config.judge is not None
    judge = config.judge
    messages = rubric.build_messages(item)
    response_format = _response_format_for_rubric(rubric, judge.structured_output)
    base_seed = judge.generation.seed
    prompt_tokens = 0
    completion_tokens = 0
    total_latency = 0.0
    last_raw = ""
    last_error: str | None = None
    verdict: JudgeVerdict | None = None
    used_seed = base_seed
    attempts = 0
    for idx in range(1 + judge.max_parse_retries):
        attempts = idx + 1
        used_seed = base_seed + idx
        attempt_settings = judge.generation.model_copy(
            update={"seed": used_seed, "response_format": response_format}
        )
        completion = model_client.judge_chat(messages, attempt_settings)
        prompt_tokens += max(0, completion.prompt_tokens)
        completion_tokens += max(0, completion.tokens)
        total_latency += max(0.0, completion.seconds)
        last_raw = completion.text
        try:
            verdict = rubric.parse(completion.text, item)
            last_error = None
            break
        except JudgeParseError as error:
            last_error = str(error)
    return _build_output_record(
        item,
        rubric,
        config,
        run_id,
        used_seed=used_seed,
        verdict=verdict,
        raw_output=last_raw,
        error=last_error,
        attempts=attempts,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_seconds=total_latency,
        now_iso=now_iso,
    )


def _fold_latest_records(
    records: Sequence[JudgeOutputRecord],
) -> dict[tuple[str, str], JudgeOutputRecord]:
    return {record.natural_key: record for record in records}


def _select_pending_items(
    items: Sequence[JudgeItem],
    latest: dict[tuple[str, str], JudgeOutputRecord],
    *,
    retry_failed: bool,
) -> list[JudgeItem]:
    pending: list[JudgeItem] = []
    for item in items:
        existing = latest.get(item.natural_key)
        if existing is None or (existing.status == "failed" and retry_failed):
            pending.append(item)
    return pending


def _compute_metrics(
    items: Sequence[JudgeItem],
    latest: dict[tuple[str, str], JudgeOutputRecord],
    stats: JudgeRunStats,
) -> Metrics:
    records = [latest[item.natural_key] for item in items if item.natural_key in latest]
    ok_count = sum(1 for r in records if r.status == "ok")
    failed_count = sum(1 for r in records if r.status == "failed")
    pending_count = max(0, len(items) - len(records))
    prompt_tokens = sum(r.prompt_tokens for r in records)
    completion_tokens = sum(r.completion_tokens for r in records)
    mean_latency = sum(r.latency_seconds for r in records) / len(records) if records else 0.0
    return {
        "total_items": float(stats.total_items),
        "processed_this_run": float(stats.processed_this_run),
        "ok_count": float(ok_count),
        "failed_count": float(failed_count),
        "pending_count": float(pending_count),
        "paused": 1.0 if stats.paused else 0.0,
        "vram_released": 1.0 if stats.vram_released else 0.0,
        "total_prompt_tokens": float(prompt_tokens),
        "total_completion_tokens": float(completion_tokens),
        "mean_latency_seconds": float(mean_latency),
    }


class JudgeRun(RunLifecycle):
    """`RunLifecycle` subclass overriding only `work` for resumable LLM judging."""

    def __init__(
        self,
        services: Services,
        *,
        rubric_registry: RubricRegistry,
        item_source: JudgeItemSource,
        model_client: JudgeModelClient,
        result_sink_factory: Callable[[Path], JudgeResultSink],
        state_store_factory: Callable[[Path], ResumableState],
        pause_signal_factory: Callable[[Path], PauseSignal],
        vram_verifier: VramVerifier,
        blackout_guard: BlackoutGuard,
        host: HostSpec,
        config_path_label: str,
        items_path_label: str,
        eval_sets: Sequence[str] = (),
        limit: int | None = None,
        resume_dir: Path | None = None,
        retry_failed: bool = False,
        max_vram_wait_polls: int = 60,
        vram_poll_seconds: float = 0.5,
    ) -> None:
        super().__init__(services, host=host)
        self.rubric_registry = rubric_registry
        self.item_source = item_source
        self.model_client = model_client
        self.result_sink_factory = result_sink_factory
        self.state_store_factory = state_store_factory
        self.pause_signal_factory = pause_signal_factory
        self.vram_verifier = vram_verifier
        self.blackout_guard = blackout_guard
        self.config_path_label = config_path_label
        self.items_path_label = items_path_label
        self.eval_sets = tuple(eval_sets)
        self.limit = limit
        self.resume_dir = resume_dir
        self.retry_failed = retry_failed
        self.max_vram_wait_polls = max_vram_wait_polls
        self.vram_poll_seconds = vram_poll_seconds

    def _stop_and_verify_vram(self) -> bool:
        pid = self.model_client.server_pid
        self.model_client.stop()
        if pid is None:
            return True
        for _ in range(self.max_vram_wait_polls):
            if not self.vram_verifier.is_pid_using_vram(pid):
                return True
            self.services.sleeper.sleep(self.vram_poll_seconds)
        if self.vram_verifier.is_pid_using_vram(pid):
            raise RuntimeError(f"Owned vLLM PID {pid} still holds GPU VRAM after stop")
        return True

    def _save_run_state(
        self,
        ctx: _RunContext,
        state_name: str,
        pause_reason: str | None = None,
        paused_until: str | None = None,
        vram_released: bool = False,
    ) -> None:
        assert ctx.config.model is not None and ctx.config.judge is not None
        ok_keys = sorted(f"{k[0]}:{k[1]}" for k, r in ctx.latest.items() if r.status == "ok")
        failed_keys = sorted(
            f"{k[0]}:{k[1]}" for k, r in ctx.latest.items() if r.status == "failed"
        )
        results = [
            {
                "unit_id": f"{k[0]}:{k[1]}",
                "status": "FINISHED" if r.status == "ok" else "FAILED",
                "scorer_id": r.scorer_id,
            }
            for k, r in sorted(ctx.latest.items())
        ]
        ctx.state_store.save_state(
            {
                "run_id": ctx.origin_run_id,
                "latest_mlflow_run_id": ctx.tracker.run_id,
                "workspace_dir": str(ctx.workspace_dir),
                "config_path": self.config_path_label,
                "items_path": self.items_path_label,
                "config_hash": ctx.config_hash,
                "rubric_id": ctx.rubric.rubric_id,
                "prompt_version": ctx.rubric.prompt_version,
                "prompt_hash": ctx.rubric.prompt_hash(),
                "model_id": ctx.config.model.repo,
                "revision": ctx.config.model.revision,
                "serving_mode": ctx.config.judge.serving_mode,
                "scorer_id": make_scorer_id(ctx.config.model.repo, ctx.config.model.revision),
                "eval_sets": list(self.eval_sets),
                "limit": self.limit,
                "total_items": ctx.total_items,
                "completed_keys": ok_keys,
                "failed_keys": failed_keys,
                "state": state_name,
                "pause_reason": pause_reason,
                "paused_until": paused_until,
                "vllm_pid": self.model_client.server_pid,
                "vram_released": vram_released,
                "updated_at": self.services.clock.now().astimezone(UTC).isoformat(),
                "results": results,
            }
        )

    def _tag_pause(self, run_id: str, reason: str, paused_until: str | None) -> None:
        self.services.store.tag(run_id, "pause_state", "paused")
        self.services.store.tag(run_id, "pause_reason", reason)
        if paused_until is not None:
            self.services.store.tag(run_id, "paused_until", paused_until)

    def _pause_for_user(self, ctx: _RunContext) -> tuple[bool, str | None, str | None]:
        released = self._stop_and_verify_vram()
        ctx.pause_signal.clear()
        self._save_run_state(ctx, "PAUSED", "user_pause", None, released)
        self._tag_pause(ctx.tracker.run_id, "user_pause", None)
        return True, "user_pause", None

    def _check_boundary(self, ctx: _RunContext) -> tuple[bool, str | None, str | None]:
        assert ctx.config.judge is not None
        if ctx.pause_signal.is_requested():
            return self._pause_for_user(ctx)
        if not self.blackout_guard.should_pause():
            return False, None, None
        if ctx.config.judge.blackout_action == "stop":
            released = self._stop_and_verify_vram()
            until = _next_allowed_after_stop(self.blackout_guard, self.services.clock.now())
            self._save_run_state(ctx, "PAUSED", "blackout", until, released)
            self._tag_pause(ctx.tracker.run_id, "blackout", until)
            return True, "blackout", until
        def _release() -> None:
            self._stop_and_verify_vram()

        self.blackout_guard.checkpoint(
            lambda: self._save_run_state(ctx, "PAUSED", "blackout", None, False),
            _release,
            self.model_client.start,
        )
        return False, None, None

    def _process_pending_items(
        self, ctx: _RunContext, pending: Sequence[JudgeItem]
    ) -> tuple[int, bool, str | None, str | None, bool]:
        processed = 0
        for item in pending:
            paused, reason, until = self._check_boundary(ctx)
            if paused:
                return processed, True, reason, until, True
            now_iso = self.services.clock.now().astimezone(UTC).isoformat()
            record = _judge_single_item(
                item, ctx.rubric, self.model_client, ctx.config, ctx.tracker.run_id, now_iso
            )
            ctx.sink.append(record)
            ctx.latest[item.natural_key] = record
            processed += 1
            self._save_run_state(ctx, "RUNNING", None, None, False)
            if ctx.pause_signal.is_requested():
                _, r, u = self._pause_for_user(ctx)
                return processed, True, r, u, True
        released = self._stop_and_verify_vram()
        self._save_run_state(ctx, "FINISHED", None, None, released)
        return processed, False, None, None, released

    def _run_items(self, ctx: _RunContext, pending: Sequence[JudgeItem]) -> JudgeRunStats:
        if not pending:
            self._save_run_state(ctx, "FINISHED", None, None, True)
            return JudgeRunStats(ctx.total_items, 0, False, None, None, True)
        paused, reason, until = self._check_boundary(ctx)
        if paused:
            return JudgeRunStats(ctx.total_items, 0, True, reason, until, True)
        self.model_client.start()
        self._save_run_state(ctx, "RUNNING", None, None, False)
        try:
            processed, paused, reason, until, released = self._process_pending_items(ctx, pending)
        except BaseException:
            try:
                self._stop_and_verify_vram()
            finally:
                self._save_run_state(
                    ctx, "FAILED", None, None, self.model_client.server_pid is None
                )
            raise
        finally:
            self.model_client.close()
        return JudgeRunStats(ctx.total_items, processed, paused, reason, until, released)

    def _write_artifacts(
        self, ctx: _RunContext, directory: Path, stats: JudgeRunStats, metrics: Metrics
    ) -> Path:
        assert ctx.config.model is not None
        artifact = directory / "artifact"
        self.services.storage.mkdir(artifact)
        summary: Json = {
            "workspace_dir": str(ctx.workspace_dir),
            "origin_run_id": ctx.origin_run_id,
            "run_id": ctx.tracker.run_id,
            "config_hash": ctx.config_hash,
            "scorer_id": make_scorer_id(ctx.config.model.repo, ctx.config.model.revision),
            "rubric_id": ctx.rubric.rubric_id,
            "prompt_version": ctx.rubric.prompt_version,
            "prompt_hash": ctx.rubric.prompt_hash(),
            "stats": {
                "total_items": stats.total_items,
                "processed_this_run": stats.processed_this_run,
                "paused": stats.paused,
                "pause_reason": stats.pause_reason,
                "paused_until": stats.paused_until,
                "vram_released": stats.vram_released,
            },
            "metrics": metrics,
        }
        summary_path = artifact / "judge_summary.json"
        self.services.storage.write_json(summary_path, summary)
        ctx.tracker.artifact(summary_path)
        snapshot_lines = "\n".join(rec.model_dump_json() for rec in ctx.sink.read_all())
        snapshot_path = artifact / "verdicts_snapshot.jsonl"
        self.services.storage.write_text(
            snapshot_path, f"{snapshot_lines}\n" if snapshot_lines else ""
        )
        ctx.tracker.artifact(snapshot_path)
        return artifact

    def _prepare_context(
        self, config: ExperimentConfig, directory: Path, tracker: Tracking
    ) -> tuple[_RunContext, list[JudgeItem], list[JudgeItem]]:
        assert config.judge is not None
        self.blackout_guard.run_id = tracker.run_id
        rubric = self.rubric_registry.get(config.judge.rubric_id)
        if rubric.prompt_version != config.judge.prompt_version:
            raise ValueError(
                f"Rubric prompt_version {rubric.prompt_version!r} does not match "
                f"config {config.judge.prompt_version!r}"
            )
        config_hash = compute_judge_config_hash(
            config, rubric, eval_sets=self.eval_sets, limit=self.limit
        )
        workspace_dir = self.resume_dir if self.resume_dir is not None else directory
        state_store = self.state_store_factory(workspace_dir / "judge_state.json")
        pause_signal = self.pause_signal_factory(workspace_dir / "pause.request")
        origin_run_id = tracker.run_id
        if self.resume_dir is not None:
            prior = state_store.load_state()
            prior_hash = prior.get("config_hash")
            if not isinstance(prior_hash, str):
                raise ValueError(f"Missing config_hash in resume state: {workspace_dir}")
            if prior_hash != config_hash:
                raise ConfigMismatchError(
                    f"Refusing resume: config hash changed ({prior_hash[:12]} != {config_hash[:12]})"
                )
            raw_origin = prior.get("run_id")
            if isinstance(raw_origin, str) and raw_origin.strip():
                origin_run_id = raw_origin
            pause_signal.clear()
        items = self.item_source.load_items(eval_sets=self.eval_sets, limit=self.limit)
        sink = self.result_sink_factory(workspace_dir / "verdicts.jsonl")
        latest = _fold_latest_records(sink.read_all())
        pending = _select_pending_items(items, latest, retry_failed=self.retry_failed)
        ctx = _RunContext(
            config=config,
            rubric=rubric,
            config_hash=config_hash,
            workspace_dir=workspace_dir,
            origin_run_id=origin_run_id,
            tracker=tracker,
            total_items=len(items),
            latest=latest,
            sink=sink,
            state_store=state_store,
            pause_signal=pause_signal,
        )
        return ctx, items, pending

    def work(
        self, config: ExperimentConfig, dataset: Path | None, directory: Path, tracker: Tracking
    ) -> tuple[Metrics, Path]:
        _ = dataset
        try:
            ctx, items, pending = self._prepare_context(config, directory, tracker)
            stats = self._run_items(ctx, pending)
            metrics = _compute_metrics(items, ctx.latest, stats)
            artifact = self._write_artifacts(ctx, directory, stats, metrics)
            return metrics, artifact
        finally:
            self.model_client.close()
