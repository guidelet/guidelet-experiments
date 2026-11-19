"""External I/O, CSV/JSONL, pause/VRAM, and vLLM adapters for the judge module."""

import csv
import json
import logging
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

from gx.baseline.types import Completion, Generation
from gx.modules.judge.models import (
    ChatMessage,
    DuplicateItemKeyError,
    HumanLabelLoadResult,
    HumanLabelRecord,
    HumanSourceSlug,
    JudgeItem,
    JudgeOutputRecord,
    parse_compact_evidence,
)
from gx.modules.judge.rubrics import BaremV14Rubric
from gx.ports import CommandRunner, Json, ServingInference

logger = logging.getLogger(__name__)

REQUIRED_HUMAN_CSV_COLUMNS: tuple[str, ...] = (
    "sourceSubmissionId",
    "source",
    "evalSet",
    "raterId",
    "rubricVersion",
    "B1_level",
    "B1_naReason",
    "B2_level",
    "B3_level",
    "B1_evidence",
    "B2_evidence",
    "B3_evidence",
    "round",
)


class JsonlItemSource:
    """Reads and validates submission bundles from UTF-8 JSONL files."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load_items(
        self,
        *,
        eval_sets: Sequence[str] | None = None,
        limit: int | None = None,
    ) -> list[JudgeItem]:
        if limit is not None and limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit!r}")
        if not self.path.is_file():
            raise FileNotFoundError(f"Judge bundle JSONL not found: {self.path}")
        items: list[JudgeItem] = []
        seen_keys: set[tuple[str, str]] = set()
        with self.path.open("r", encoding="utf-8-sig") as stream:
            for line_no, raw_line in enumerate(stream, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    raw_obj = json.loads(stripped)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSON in bundle {self.path} line {line_no}: {error.msg}"
                    ) from error
                item = JudgeItem.model_validate(raw_obj)
                if item.natural_key in seen_keys:
                    raise DuplicateItemKeyError(
                        f"Duplicate natural key ({item.source}, {item.source_submission_id}) "
                        f"at line {line_no} of {self.path}"
                    )
                seen_keys.add(item.natural_key)
                items.append(item)
        if eval_sets:
            allowed = set(eval_sets)
            items = [item for item in items if allowed.intersection(item.eval_sets)]
        if limit is not None:
            items = items[:limit]
        return items


def _parse_optional_int(raw: str, *, field_name: str, row_num: int) -> int | None:
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        return int(stripped)
    except ValueError as error:
        raise ValueError(
            f"Invalid integer for {field_name!r} at CSV row {row_num}: {raw!r}"
        ) from error


def _parse_required_int(raw: str, *, field_name: str, row_num: int) -> int:
    value = _parse_optional_int(raw, field_name=field_name, row_num=row_num)
    if value is None:
        raise ValueError(f"Missing required integer for {field_name!r} at CSV row {row_num}")
    return value


def _parse_human_source(raw: str, row_num: int) -> HumanSourceSlug:
    stripped = raw.strip()
    if stripped == "CODENET":
        return "CODENET"
    if stripped == "OPENR1":
        return "OPENR1"
    if stripped == "CODEFORCES":
        return "CODEFORCES"
    raise ValueError(f"Unsupported source {raw!r} at CSV row {row_num}")


def _row_to_human_label(row: dict[str, str], row_num: int) -> HumanLabelRecord:
    source = _parse_human_source(row["source"], row_num)
    b1_na_raw = (row["B1_naReason"] or "").strip() or None
    return HumanLabelRecord(
        source=source,
        source_submission_id=(row["sourceSubmissionId"] or "").strip(),
        eval_set=(row["evalSet"] or "").strip(),
        rater_id=(row["raterId"] or "").strip(),
        rubric_version=(row["rubricVersion"] or "").strip(),
        b1_level=_parse_optional_int(row["B1_level"] or "", field_name="B1_level", row_num=row_num),
        b1_na_reason=b1_na_raw,
        b2_level=_parse_required_int(row["B2_level"] or "", field_name="B2_level", row_num=row_num),
        b3_level=_parse_required_int(row["B3_level"] or "", field_name="B3_level", row_num=row_num),
        b1_evidence=parse_compact_evidence(row["B1_evidence"] or ""),
        b2_evidence=parse_compact_evidence(row["B2_evidence"] or ""),
        b3_evidence=parse_compact_evidence(row["B3_evidence"] or ""),
        round=_parse_optional_int(row["round"] or "", field_name="round", row_num=row_num),
    )


class HumanLabelCsv:
    """Reads UTF-8-SIG human label CSV exports from `guidelet-data-system` (v1.4 only)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load_labels(self) -> HumanLabelLoadResult:
        if not self.path.is_file():
            raise FileNotFoundError(f"Human label CSV not found: {self.path}")
        records: list[HumanLabelRecord] = []
        skipped_versions: dict[str, int] = {}
        skipped_count = 0
        seen_keys: set[tuple[str, str, str, str]] = set()
        with self.path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            fieldnames = set(reader.fieldnames or ())
            missing = [col for col in REQUIRED_HUMAN_CSV_COLUMNS if col not in fieldnames]
            if missing:
                raise ValueError(f"Missing required CSV columns in {self.path}: {missing}")
            for row_num, row in enumerate(reader, start=2):
                version = (row["rubricVersion"] or "").strip()
                if "v1.4" not in version:
                    skipped_count += 1
                    key = version or "<empty>"
                    skipped_versions[key] = skipped_versions.get(key, 0) + 1
                    continue
                record = _row_to_human_label(row, row_num)
                dedup_key = (
                    record.canonical_source,
                    record.source_submission_id,
                    record.eval_set,
                    record.rater_id,
                )
                if dedup_key in seen_keys:
                    raise ValueError(
                        f"Duplicate human label row {dedup_key} at CSV row {row_num}"
                    )
                seen_keys.add(dedup_key)
                records.append(record)
        logger.info(
            "Loaded %d v1.4 human labels from %s (skipped %d non-v1.4 rows: %s)",
            len(records),
            self.path,
            skipped_count,
            skipped_versions,
        )
        return HumanLabelLoadResult(
            records=records,
            skipped_other_rubric_count=skipped_count,
            skipped_rubric_versions=skipped_versions,
        )


def load_barem_v14_rubric(
    prompts_root: Path,
    prompt_version: str = "barem-v1.4",
) -> BaremV14Rubric:
    """Load versioned `barem-v1.4` prompt assets from disk into `BaremV14Rubric`."""
    version_dir = prompts_root / prompt_version
    rubric_md = (version_dir / "rubric.md").read_text(encoding="utf-8")
    system_instructions = (version_dir / "system_instructions.txt").read_text(encoding="utf-8")
    user_template = (version_dir / "user_template.txt").read_text(encoding="utf-8")
    return BaremV14Rubric(
        rubric_md,
        system_instructions,
        user_template,
        prompt_version=prompt_version,
    )


class FileJudgeResultSink:
    """Append-only UTF-8 JSONL sink for per-item judge output records."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def append(self, record: JudgeOutputRecord) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = record.model_dump_json() + "\n"
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())

    def read_all(self) -> list[JudgeOutputRecord]:
        if not self.path.is_file():
            return []
        records: list[JudgeOutputRecord] = []
        with self.path.open("r", encoding="utf-8") as stream:
            for line in stream:
                stripped = line.strip()
                if stripped:
                    records.append(JudgeOutputRecord.model_validate_json(stripped))
        return records


class FilePauseSignal:
    """File-backed pause request flag checked at item boundaries."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def is_requested(self) -> bool:
        return self.path.is_file()

    def request(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("pause\n", encoding="utf-8")

    def clear(self) -> None:
        self.path.unlink(missing_ok=True)


class OwnedVllmServer(ServingInference, Protocol):
    """Structural contract for an owned vLLM serving process exposing `server_pid`."""

    @property
    def server_pid(self) -> int | None: ...


class ManagedVllmJudgeClient:
    """`JudgeModelClient` adapter delegating process ownership and HTTP calls to an owned vLLM."""

    def __init__(
        self, server_or_factory: OwnedVllmServer | Callable[[], OwnedVllmServer]
    ) -> None:
        if callable(server_or_factory):
            self._vllm: OwnedVllmServer | None = None
            self._factory: Callable[[], OwnedVllmServer] | None = server_or_factory
        else:
            self._vllm = server_or_factory
            self._factory = None

    @property
    def vllm(self) -> OwnedVllmServer:
        if self._vllm is None:
            assert self._factory is not None
            self._vllm = self._factory()
        return self._vllm

    @property
    def server_pid(self) -> int | None:
        if self._vllm is None:
            return None
        return self._vllm.server_pid

    def start(self) -> None:
        self.vllm.start()

    def stop(self) -> None:
        if self._vllm is not None:
            self._vllm.stop()

    def close(self) -> None:
        if self._vllm is not None:
            self._vllm.close()

    def judge_chat(
        self,
        messages: Sequence[ChatMessage],
        settings: Generation,
    ) -> Completion:
        chat_settings = settings.model_copy(
            update={"messages": [message.to_dict() for message in messages]}
        )
        return self.vllm.generate("", chat_settings)


class NvidiaVramVerifier:
    """Read-only GPU compute-app verifier confirming an owned PID released VRAM."""

    def __init__(self, commands: CommandRunner, *, is_windows: bool | None = None) -> None:
        self.commands = commands
        self._is_windows = (sys.platform == "win32") if is_windows is None else is_windows

    def _session_pids(self, pid: int) -> set[int]:
        pids = {pid}
        if self._is_windows:
            return pids
        rc, out = self.commands.run_unchecked(["ps", "--sid", str(pid), "-o", "pid="])
        if rc == 0:
            for token in out.split():
                if token.isdigit():
                    pids.add(int(token))
        return pids

    def is_pid_using_vram(self, pid: int) -> bool:
        owned_pids = self._session_pids(pid)
        output = self.commands.output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ]
        )
        for line in output.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            parts = [part.strip() for part in stripped.split(",")]
            if len(parts) < 2:
                continue
            try:
                app_pid = int(parts[0])
            except ValueError:
                continue
            if app_pid not in owned_pids:
                continue
            try:
                used_mib = float(parts[1])
            except ValueError:
                return True
            if used_mib > 0:
                return True
        return False


def _read_json_if_exists(path: Path) -> Json | None:
    if not path.is_file():
        return None
    loaded = json.loads(path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else None


def find_judge_workspace(runs_dir: Path, run_id: str) -> Path:
    """Locate the canonical judge workspace directory matching `run_id`."""
    judge_root = runs_dir / "judge"
    if not judge_root.is_dir():
        raise FileNotFoundError(f"No judge runs directory at {judge_root}")
    direct = judge_root / run_id
    if direct.is_dir():
        state = _read_json_if_exists(direct / "judge_state.json")
        if state and isinstance(state.get("workspace_dir"), str):
            return Path(str(state["workspace_dir"]))
        return direct
    for candidate in sorted(judge_root.iterdir()):
        if not candidate.is_dir():
            continue
        state = _read_json_if_exists(candidate / "judge_state.json")
        if state and run_id in {state.get("run_id"), state.get("latest_mlflow_run_id")}:
            ws = state.get("workspace_dir")
            return Path(str(ws)) if isinstance(ws, str) else candidate
        meta = _read_json_if_exists(candidate / "run_meta.json")
        if meta and meta.get("mlflow_run_id") == run_id:
            summary = _read_json_if_exists(candidate / "artifact" / "judge_summary.json")
            if summary and isinstance(summary.get("workspace_dir"), str):
                return Path(str(summary["workspace_dir"]))
            return candidate
    raise FileNotFoundError(f"Judge run {run_id!r} not found under {judge_root}")
