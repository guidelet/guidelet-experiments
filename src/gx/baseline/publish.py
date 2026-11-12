"""Publish immutable per-model report snapshots using the local Git credential.

Invoked by the existing monitor, never by the inference server. No GitHub token
is copied to A6000, and no source/code/model artifacts are staged.
"""

import argparse
import json
from pathlib import Path

from gx.ports import CommandRunner, Json


def _validate_publish_branch(
    root: Path, state: Json, branch: str, commands: CommandRunner
) -> None:
    if branch in {"main", "master"} or state.get("report_branch") != branch:
        raise ValueError("Report destination must be the configured feature branch")
    current = commands.output(["git", "branch", "--show-current"], cwd=root).strip()
    if current != branch:
        raise RuntimeError("Use the dedicated report branch worktree")
    commands.output(["git", "check-ref-format", "--branch", branch], cwd=root)


def _collect_publish_events(state: Json, reports: Path) -> list[tuple[str, Path]]:
    events: list[tuple[str, Path]] = []
    for row in state.get("results", []):
        if row["status"] in {"FINISHED", "SKIPPED"}:
            number = int(row["priority"])
            events.append((f"model:{number}", reports / f"REPORT_BASELINE-{number:02}.md"))
    if state["status"] in {"completed", "blocked", "blocked_license"}:
        events.append((f"state:{state['status']}", reports / "REPORT_BASELINE.md"))
    return events


def _push_single_event(
    root: Path,
    branch: str,
    commands: CommandRunner,
    event: str,
    source: Path,
    state: Json,
    done: set[str],
    marker: Path,
) -> None:
    content = source.read_text(encoding="utf-8")
    (root / "REPORT_BASELINE.md").write_text(content, encoding="utf-8")
    changed = commands.output(
        ["git", "status", "--porcelain", "--", "REPORT_BASELINE.md"], cwd=root
    )
    if changed.strip():
        commands.output(
            [
                "git",
                "commit",
                "--only",
                "-m",
                f"report: baseline {event} ({state['queue_run_id'][:8]})",
                "--",
                "REPORT_BASELINE.md",
            ],
            cwd=root,
        )
    # Retry a failed push without creating another commit. Never force push.
    commands.output(["git", "push", "origin", f"HEAD:refs/heads/{branch}"], cwd=root)
    done.add(event)
    marker.parent.mkdir(parents=True, exist_ok=True)
    temp = marker.with_suffix(".tmp")
    temp.write_text(
        json.dumps({"queue_run_id": state["queue_run_id"], "events": sorted(done)}),
        encoding="utf-8",
    )
    temp.replace(marker)


def publish_reports(
    root: Path, state: Json, reports: Path, branch: str, commands: CommandRunner
) -> list[str]:
    _validate_publish_branch(root, state, branch, commands)
    marker = root / ".tools/baseline-published.json"
    previous = json.loads(marker.read_text(encoding="utf-8")) if marker.exists() else {}
    done = (
        set(previous.get("events", []))
        if previous.get("queue_run_id") == state["queue_run_id"]
        else set()
    )
    events = _collect_publish_events(state, reports)
    pushed = []
    for event, source in events:
        if event in done:
            continue
        if not source.exists() and state.get("previous_queue_run_id"):
            inherited = reports.parent / str(state["previous_queue_run_id"]) / source.name
            if inherited.exists():
                source = inherited
        _push_single_event(root, branch, commands, event, source, state, done, marker)
        pushed.append(event)
    # Preserve the latest live view locally even when it includes a waiting state.
    latest = reports / "REPORT_BASELINE.md"
    if latest.exists():
        (root / "REPORT_BASELINE.md").write_text(
            latest.read_text(encoding="utf-8"), encoding="utf-8"
        )
    return pushed


def main() -> None:
    from gx.composition import wire_publish_reports

    parser = argparse.ArgumentParser()
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--branch", required=True)
    args = parser.parse_args()
    state: Json = json.loads(args.state.read_text(encoding="utf-8"))
    print(
        json.dumps(
            {
                "pushed": wire_publish_reports(Path.cwd(), state, args.reports, args.branch)
            }
        )
    )


if __name__ == "__main__":
    main()
