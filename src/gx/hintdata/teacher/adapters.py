import json
import os
from collections.abc import Callable, Iterable
from importlib import import_module
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Protocol, cast

import httpx
from pydantic import ValidationError

from gx.modules.m2_pilot.parsers import ChatMessage
from gx.ports import Sleeper
from gx.validation import StrictModel

from .models import AcceptedSample, HintRow, TeacherConfig
from .ports import Completion, ServerError


class JsonlSource:
    def __init__(self, path: Path, done_manifest: Path | None = None) -> None:
        self.path = path
        self.done_manifest = done_manifest
        self.offset = 0

    def read(self, limit: int) -> list[AcceptedSample]:
        if not self.path.exists() and self.done_manifest is not None and not self.finished():
            return []
        samples: list[AcceptedSample] = []
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            for _ in range(limit):
                line = stream.readline()
                if not line.endswith(b"\n"):
                    break
                samples.append(AcceptedSample.model_validate_json(line, strict=True))
                self.offset = stream.tell()
        return samples

    def finished(self) -> bool:
        if self.done_manifest is None:
            return True
        try:
            manifest = json.loads(self.done_manifest.read_bytes())
        except (FileNotFoundError, ValueError):
            return False
        return isinstance(manifest, dict) and manifest.get("status") == "complete"


def atomic_write(path: Path, chunks: Iterable[str]) -> None:
    with NamedTemporaryFile(
        dir=path.parent, delete=False, mode="w", encoding="utf-8", newline="\n"
    ) as file:
        temporary = Path(file.name)
        try:
            file.writelines(chunks)
            file.flush()
            os.fsync(file.fileno())
        except BaseException:
            file.close()
            temporary.unlink()
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class JsonlSink:
    """Append durable rows under the writer lock and replace snapshots for repairs."""

    def __init__(self, folder: Path) -> None:
        self.path = folder / "hints.jsonl"
        self.manifest_path = folder / "teacher_manifest.json"
        self._rows: dict[str, HintRow] = {}
        self._lines: dict[str, str] = {}
        if self.path.exists():
            partial = False
            with self.path.open("rb") as file:
                while line := file.readline():
                    if not line.endswith(b"\n"):
                        partial = True
                        break
                    row = HintRow.model_validate_json(line)
                    if row.sample_id in self._rows:
                        raise ValueError(f"Duplicate result for {row.sample_id}")
                    self._rows[row.sample_id] = row
                    self._lines[row.sample_id] = line.decode()
            if partial:
                atomic_write(self.path, self._lines.values())

    def rows(self) -> dict[str, HintRow]:
        return self._rows.copy()

    def write(self, row: HintRow) -> None:
        line = row.model_dump_json() + "\n"
        if row.sample_id in self._lines:
            updated = {**self._lines, row.sample_id: line}
            atomic_write(self.path, updated.values())
        else:
            with self.path.open("ab") as file:
                file.write(line.encode("utf-8"))
                file.flush()
                os.fsync(file.fileno())
        self._lines[row.sample_id] = line
        self._rows[row.sample_id] = row

    def manifest(self, report: dict[str, object]) -> None:
        atomic_write(self.manifest_path, (json.dumps(report, ensure_ascii=False, indent=2), "\n"))


class Tokenizer(Protocol):
    def apply_chat_template(
        self,
        messages: list[ChatMessage],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
        return_dict: bool,
    ) -> list[int]: ...


class GemmaCounter:
    def __init__(self, config: TeacherConfig, tokenizer: Tokenizer | None = None) -> None:
        if tokenizer is None:
            try:
                auto_tokenizer = import_module("transformers").AutoTokenizer
            except ImportError as exc:
                raise RuntimeError(
                    "Run with the Gemma-compatible transformers environment"
                ) from exc
            tokenizer = cast(
                Tokenizer,
                auto_tokenizer.from_pretrained(config.model_id, revision=config.revision),
            )
        self.tokenizer = tokenizer
        self.enable_thinking = config.generation.enable_thinking
        self.lock = Lock()

    def count(self, messages: list[ChatMessage]) -> int:
        with self.lock:
            ids = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=self.enable_thinking,
                return_dict=False,
            )
        return len(ids)


class ResponseUsage(StrictModel, extra="ignore"):
    prompt_tokens: int
    completion_tokens: int


class ResponseMessage(StrictModel, extra="ignore"):
    content: str | None


class ResponseChoice(StrictModel, extra="ignore"):
    message: ResponseMessage
    finish_reason: str


class ChatResponse(StrictModel, extra="ignore"):
    model: str
    usage: ResponseUsage
    choices: list[ResponseChoice]


class VllmClient:
    def __init__(
        self,
        config: TeacherConfig,
        http: httpx.Client,
        sleeper: Sleeper,
        paused: Callable[[], bool],
    ) -> None:
        self.config = config
        self.http = http
        self.sleeper = sleeper
        self.paused = paused

    def complete(self, messages: list[ChatMessage]) -> Completion:
        generation = self.config.generation.model_dump(exclude={"enable_thinking"})
        data = {
            **generation,
            "model": self.config.model_id,
            "messages": messages,
            "seed": self.config.seed,
            "chat_template_kwargs": {"enable_thinking": self.config.generation.enable_thinking},
        }
        url = str(self.config.serving.base_url).rstrip("/") + "/chat/completions"
        last_error: Exception | None = None
        for attempt in range(self.config.serving.attempts):
            if self.paused():
                break
            try:
                response = self.http.post(url, json=data)
                response.raise_for_status()
                payload = ChatResponse.model_validate_json(response.content)
                if payload.model != self.config.model_id or len(payload.choices) != 1:
                    raise ServerError("Unexpected model or number of choices from teacher endpoint")
                choice = payload.choices[0]
                return Completion(
                    choice.message.content or "",
                    payload.usage.prompt_tokens,
                    payload.usage.completion_tokens,
                    choice.finish_reason,
                )
            except (httpx.HTTPError, ValidationError) as exc:
                last_error = exc
                if (
                    isinstance(exc, httpx.HTTPStatusError)
                    and exc.response.status_code < 500
                    and exc.response.status_code not in (408, 429)
                ):
                    break
                if attempt + 1 < self.config.serving.attempts and not self.paused():
                    self.sleeper.sleep(self.config.serving.retry_delay_seconds)
        raise ServerError("Teacher request failed or serving paused") from last_error
