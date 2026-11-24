import hashlib
import json
import os
from pathlib import Path
from time import monotonic

import httpx
from pydantic import Field, ValidationError

from gx.hintdata.teacher.adapters import ChatResponse, atomic_write
from gx.ports import Sleeper
from gx.validation import StrictModel

from .job import ContextOverflow, InputSnapshot, JudgeReply, ServerError
from .models import JudgeConfig, JudgeItem, Rubric, Verdict


class JsonlInput:
    def __init__(self, path: Path) -> None:
        self.path = path

    def snapshot(self) -> InputSnapshot:
        items = []
        seen: set[str] = set()
        digest = hashlib.sha256()
        with self.path.open("rb") as file:
            for line in file:
                if not line.endswith(b"\n"):
                    raise ValueError("Publish the complete input JSONL before judging")
                digest.update(line)
                item = JudgeItem.model_validate_json(line, strict=True)
                if item.item_id in seen:
                    raise ValueError(f"Duplicate input item_id: {item.item_id}")
                items.append(item)
                seen.add(item.item_id)
        if not items:
            raise ValueError("Judge input is empty")
        return InputSnapshot(items, digest.hexdigest())


class JsonlVerdicts:
    """Use under the caller's exclusive output-directory lock."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.path = directory / "judge_verdicts.jsonl"

    def begin(self, lineage: dict[str, object]) -> dict[str, Verdict]:
        path = self.directory / "judge_run.json"
        if path.exists():
            if json.loads(path.read_bytes()) != lineage:
                raise ValueError("Resume requires identical input, config, prompt and git SHA")
        else:
            if self.path.exists():
                raise ValueError("Existing verdicts have no run lineage")
            atomic_write(path, (json.dumps(lineage, ensure_ascii=False), "\n"))
        rows: dict[str, Verdict] = {}
        if self.path.exists():
            with self.path.open("rb+") as file:
                while line := file.readline():
                    if not line.endswith(b"\n"):
                        file.truncate(file.tell() - len(line))
                        file.flush()
                        os.fsync(file.fileno())
                        break
                    row = Verdict.model_validate_json(line, strict=True)
                    if row.item_id in rows:
                        raise ValueError(f"Duplicate persisted verdict: {row.item_id}")
                    rows[row.item_id] = row
        return rows

    def append(self, verdict: Verdict) -> None:
        with self.path.open("ab") as file:
            file.write((verdict.model_dump_json() + "\n").encode("utf-8"))
            file.flush()
            os.fsync(file.fileno())

    def report(self, manifest: dict[str, object]) -> None:
        atomic_write(self.directory / "judge_manifest.json", (json.dumps(manifest, indent=2), "\n"))


class Tokenization(StrictModel, extra="ignore"):
    count: int = Field(ge=0)


class OpenAICompatibleJudge:
    def __init__(self, config: JudgeConfig, http: httpx.Client, sleeper: Sleeper) -> None:
        self.config = config
        self.http = http
        self.sleeper = sleeper
        self.base = str(config.base_url).rstrip("/")

    def _post(self, url: str, payload: dict[str, object]) -> bytes:
        for attempt in range(self.config.attempts):
            try:
                response = self.http.post(url, json=payload)
                response.raise_for_status()
                return response.content
            except httpx.HTTPError as exc:
                if isinstance(exc, httpx.HTTPStatusError):
                    code = exc.response.status_code
                    if code in (400, 413) and self.config.transport != "vllm":
                        try:
                            body = exc.response.json()
                            error = body.get("error") if isinstance(body, dict) else None
                        except ValueError:
                            error = None
                        if isinstance(error, dict) and error.get("code") in (
                            "context_length_exceeded", "context_window_exceeded",
                        ):
                            raise ContextOverflow("Judge item exceeds provider context") from exc
                    if code < 500 and code not in (408, 429):
                        raise ServerError(f"Judge endpoint returned HTTP {code}") from exc
                if attempt + 1 == self.config.attempts:
                    raise ServerError("Pinned judge endpoint unavailable") from exc
                self.sleeper.sleep(
                    self.config.retry_delay_seconds * self.config.retry_backoff_multiplier**attempt
                )
        raise AssertionError("attempts must be positive")

    def grade(self, messages: list[dict[str, str]]) -> JudgeReply:
        started = monotonic()
        config = self.config
        common: dict[str, object] = {
            "model": config.model_id,
            "messages": messages,
        }
        schema = Rubric.model_json_schema()
        options: dict[str, object] = {
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "lak_verdict", "strict": True, "schema": schema},
            },
        }
        if config.api_response_format == "json_object":
            options = {"response_format": {"type": "json_object"}}
        if config.transport == "vllm":
            if config.enable_thinking is not None:
                common["chat_template_kwargs"] = {"enable_thinking": config.enable_thinking}
            self._check_vllm_context(common)
            options = {"structured_outputs": {"json": schema}}
        if config.reasoning_effort:
            options["reasoning_effort"] = config.reasoning_effort
        raw = self._post(
            self.base + "/chat/completions",
            {
                **common,
                **options,
                "temperature": config.temperature,
                "seed": config.seed,
                "max_tokens": config.max_tokens,
            },
        )
        try:
            result = ChatResponse.model_validate_json(raw, strict=True)
        except ValidationError as exc:
            raise ServerError("Invalid judge completion envelope") from exc
        if result.model != config.model_id or len(result.choices) != 1:
            raise ServerError("Unexpected model or choice count from judge endpoint")
        return JudgeReply(
            result.choices[0].message.content or "", raw.decode(),
            result.usage.prompt_tokens, result.usage.completion_tokens, monotonic() - started,
        )

    def _check_vllm_context(self, common: dict[str, object]) -> None:
        config = self.config
        tokens = self._post(
            self.base.removesuffix("/v1") + "/tokenize",
            {**common, "add_generation_prompt": True},
        )
        try:
            count = Tokenization.model_validate_json(tokens, strict=True).count
        except ValidationError as exc:
            raise ServerError("Invalid judge tokenization response") from exc
        if count + config.max_tokens > config.max_model_len:
            raise ContextOverflow("Judge item exceeds context with completion reserved")


class OllamaMessage(StrictModel, extra="ignore"):
    content: str


class OllamaResponse(StrictModel, extra="ignore"):
    model: str
    message: OllamaMessage
    prompt_eval_count: int
    eval_count: int
    done: bool


class OllamaCloudJudge(OpenAICompatibleJudge):
    def grade(self, messages: list[dict[str, str]]) -> JudgeReply:
        config = self.config
        started = monotonic()
        raw = self._post(self.base + "/chat", {
            "model": config.model_id,
            "messages": messages,
            "think": config.reasoning_effort,
            "stream": False,
            "options": {
                "temperature": config.temperature,
                "seed": config.seed,
                "num_predict": config.max_tokens,
                "num_ctx": config.max_model_len,
            },
        })
        try:
            reply = OllamaResponse.model_validate_json(raw, strict=True)
        except ValidationError as exc:
            raise ServerError("Invalid Ollama chat envelope") from exc
        if reply.model != config.model_id or not reply.done:
            raise ServerError("Unexpected Ollama model or incomplete response")
        return JudgeReply(
            reply.message.content, raw.decode(), reply.prompt_eval_count,
            reply.eval_count, monotonic() - started,
        )
