"""CLI entrypoints and pause/status helpers for `gx-judge`."""

import argparse
import json
import os
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path

from gx.blackout import JsonStateStore
from gx.modules.judge.adapters import (
    FileJudgeResultSink,
    FilePauseSignal,
    find_judge_workspace,
)
from gx.modules.judge.engine import _fold_latest_records
from gx.modules.judge.ports import VramVerifier
from gx.ports import Clock, Json, Sleeper


def _parse_eval_sets(raw_sets: Sequence[str] | None) -> tuple[str, ...]:
    if not raw_sets:
        return ()
    parsed: list[str] = []
    for entry in raw_sets:
        for part in entry.split(","):
            cleaned = part.strip()
            if cleaned and cleaned not in parsed:
                parsed.append(cleaned)
    return tuple(parsed)


def _verify_vram_released_if_pid(
    state: Json,
    vram_verifier: VramVerifier | None,
) -> bool:
    released = bool(state.get("vram_released", False))
    pid = state.get("vllm_pid")
    if isinstance(pid, int) and vram_verifier is not None and vram_verifier.is_pid_using_vram(pid):
        return False
    return released and pid is None


def _wait_until_paused(
    run_id: str,
    workspace: Path,
    store: JsonStateStore,
    observed_pid: object,
    *,
    timeout_seconds: float,
    poll_seconds: float,
    clock: Clock,
    sleeper: Sleeper,
    vram_verifier: VramVerifier | None,
) -> Json:
    deadline = clock.now() + timedelta(seconds=timeout_seconds)
    while True:
        latest = store.load_state()
        if isinstance(latest.get("vllm_pid"), int):
            observed_pid = latest["vllm_pid"]
        latest_state = latest.get("state")
        if latest_state in {"PAUSED", "FINISHED", "FAILED"}:
            pid_clear = True
            if isinstance(observed_pid, int) and vram_verifier is not None:
                pid_clear = not vram_verifier.is_pid_using_vram(observed_pid)
            if not pid_clear or not bool(latest.get("vram_released", False)):
                raise RuntimeError(
                    f"Judge run {run_id!r} entered {latest_state!r} without confirmed VRAM release"
                )
            return {
                "run_id": run_id,
                "workspace_dir": str(workspace),
                "state": latest_state,
                "vram_released": True,
                "pause_reason": latest.get("pause_reason"),
                "released_pid": observed_pid,
            }
        if clock.now() >= deadline:
            raise TimeoutError(
                f"Timed out waiting {timeout_seconds}s for judge run {run_id!r} to pause"
            )
        sleeper.sleep(poll_seconds)


def pause_judge_run(
    run_id: str,
    runs_dir: Path,
    *,
    wait: bool = True,
    timeout_seconds: float = 120.0,
    poll_seconds: float = 0.5,
    clock: Clock,
    sleeper: Sleeper,
    vram_verifier: VramVerifier | None = None,
) -> Json:
    """Write a pause flag for `run_id` and wait for owned vLLM shutdown & VRAM release."""
    workspace = find_judge_workspace(runs_dir, run_id)
    store = JsonStateStore(workspace / "judge_state.json")
    signal = FilePauseSignal(workspace / "pause.request")
    state = store.load_state()
    current_state = state.get("state")
    if current_state in {"PAUSED", "FINISHED", "FAILED"}:
        if not _verify_vram_released_if_pid(state, vram_verifier):
            raise RuntimeError(
                f"Judge run {run_id!r} in state {current_state!r} has unreleased GPU VRAM"
            )
        return {
            "run_id": run_id,
            "workspace_dir": str(workspace),
            "state": current_state,
            "vram_released": True,
            "pause_reason": state.get("pause_reason"),
        }
    signal.request()
    if not wait:
        return {
            "run_id": run_id,
            "workspace_dir": str(workspace),
            "state": current_state or "UNKNOWN",
            "pause_requested": True,
        }
    return _wait_until_paused(
        run_id,
        workspace,
        store,
        state.get("vllm_pid"),
        timeout_seconds=timeout_seconds,
        poll_seconds=poll_seconds,
        clock=clock,
        sleeper=sleeper,
        vram_verifier=vram_verifier,
    )


def judge_run_status(run_id: str, runs_dir: Path) -> Json:
    """Load persisted state and append-only verdict counts for `run_id`."""
    workspace = find_judge_workspace(runs_dir, run_id)
    state = JsonStateStore(workspace / "judge_state.json").load_state()
    records = FileJudgeResultSink(workspace / "verdicts.jsonl").read_all()
    latest = _fold_latest_records(records)
    ok_count = sum(1 for r in latest.values() if r.status == "ok")
    failed_count = sum(1 for r in latest.values() if r.status == "failed")
    total_items = int(state.get("total_items", len(latest)))
    return {
        "run_id": state.get("run_id", run_id),
        "latest_mlflow_run_id": state.get("latest_mlflow_run_id"),
        "workspace_dir": str(workspace),
        "state": state.get("state", "UNKNOWN"),
        "pause_reason": state.get("pause_reason"),
        "paused_until": state.get("paused_until"),
        "vram_released": bool(state.get("vram_released", False)),
        "scorer_id": state.get("scorer_id"),
        "rubric_id": state.get("rubric_id"),
        "prompt_version": state.get("prompt_version"),
        "total_items": total_items,
        "ok_count": ok_count,
        "failed_count": failed_count,
        "pending_count": max(0, total_items - ok_count - failed_count),
        "jsonl_rows": len(records),
        "updated_at": state.get("updated_at"),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gx-judge")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run LLM judge on an exported item bundle")
    run_p.add_argument("--config", required=True)
    run_p.add_argument("--items", required=True)
    run_p.add_argument("--limit", type=int, default=None)
    run_p.add_argument("--sets", action="append", default=[])
    run_p.add_argument("--allow-dirty", action="store_true")
    run_p.add_argument("--mlflow-run-id", default=None)

    pause_p = sub.add_parser("pause", help="Request graceful pause after current item")
    pause_p.add_argument("--run", required=True, dest="run_id")
    pause_p.add_argument("--runs-dir", default=None)
    pause_p.add_argument("--no-wait", action="store_true")
    pause_p.add_argument("--timeout-seconds", type=float, default=120.0)

    resume_p = sub.add_parser("resume", help="Resume a paused or incomplete judge run")
    resume_p.add_argument("--run", required=True, dest="run_id")
    resume_p.add_argument("--config", default=None)
    resume_p.add_argument("--retry-failed", action="store_true")
    resume_p.add_argument("--allow-dirty", action="store_true")
    resume_p.add_argument("--runs-dir", default=None)
    resume_p.add_argument("--mlflow-run-id", default=None)

    status_p = sub.add_parser("status", help="Show judge run state and verdict counts")
    status_p.add_argument("--run", required=True, dest="run_id")
    status_p.add_argument("--runs-dir", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    from gx.composition import (
        wire_judge_pause,
        wire_judge_resume,
        wire_judge_run,
        wire_judge_status,
    )

    args = _build_parser().parse_args(argv)
    default_runs = Path(os.environ.get("GX_RUNS_DIR", "runs"))

    if args.command == "run":
        eval_sets = _parse_eval_sets(args.sets)
        directory, metrics = wire_judge_run(
            Path(args.config),
            Path(args.items),
            eval_sets=eval_sets,
            limit=args.limit,
            allow_dirty=args.allow_dirty,
            mlflow_run_id=args.mlflow_run_id,
        )
        print(json.dumps({"directory": str(directory), "metrics": metrics}, ensure_ascii=False))
        return 0

    if args.command == "pause":
        runs_dir = Path(args.runs_dir) if args.runs_dir else default_runs
        payload = wire_judge_pause(
            args.run_id,
            runs_dir,
            wait=not args.no_wait,
            timeout_seconds=args.timeout_seconds,
        )
        print(json.dumps(payload, ensure_ascii=False))
        return 0

    if args.command == "resume":
        runs_dir = Path(args.runs_dir) if args.runs_dir else default_runs
        directory, metrics = wire_judge_resume(
            args.run_id,
            runs_dir,
            config_path=Path(args.config) if args.config else None,
            retry_failed=args.retry_failed,
            allow_dirty=args.allow_dirty,
            mlflow_run_id=args.mlflow_run_id,
        )
        print(json.dumps({"directory": str(directory), "metrics": metrics}, ensure_ascii=False))
        return 0

    runs_dir = Path(args.runs_dir) if args.runs_dir else default_runs
    payload = wire_judge_status(args.run_id, runs_dir)
    print(json.dumps(payload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
