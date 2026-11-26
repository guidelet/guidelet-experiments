import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import islice
from random import Random
from typing import Protocol

from gx.ports import Clock

from .models import JudgeConfig, JudgeInputSchema, JudgeItem, Rubric, Status, Verdict

ATTRIBUTES = ("correct", "informative", "conceal", "comprehensible", "overall")


@dataclass(frozen=True)
class InputSnapshot:
    items: Sequence[JudgeItem]
    sha256: str


class InputSource(Protocol):
    def snapshot(self) -> InputSnapshot: ...


@dataclass(frozen=True)
class JudgeReply:
    content: str
    raw_response: str
    prompt_tokens: int
    completion_tokens: int
    latency_seconds: float


class JudgeClient(Protocol):
    def grade(self, messages: list[dict[str, str]]) -> JudgeReply | str: ...


class VerdictSink(Protocol):
    def begin(self, lineage: dict[str, object]) -> dict[str, Verdict]: ...
    def append(self, verdict: Verdict) -> None: ...
    def report(self, manifest: dict[str, object]) -> None: ...


class ContextOverflow(RuntimeError):
    """The rendered input and reserved completion exceed the configured context."""


class ServerError(RuntimeError):
    """The pinned endpoint failed to return a completion."""


def judge_messages(prompt: str, item: JudgeItem) -> list[dict[str, str]]:
    evidence = {
        "level": item.level,
        "statement": item.statement,
        "incorrect_code": item.code,
        "failing_test": item.failing_test.model_dump(),
        "hint": item.hint,
        "accepted_reference": item.references[0].model_dump(include={"language", "code"}),
    }
    if item.machine_verdict is not None:
        evidence["machine_verdict"] = item.machine_verdict
    return [
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps(evidence, ensure_ascii=False)},
    ]


def parse_rubric(raw: str) -> Rubric:
    evidence = json.loads(raw)
    if isinstance(evidence, dict):
        evidence.pop("overall", None)
    return Rubric.model_validate(evidence, strict=True)


def summarize(rows: Sequence[Verdict]) -> dict[str, object]:
    counts = Counter(row.status for row in rows)
    graded = [row for row in rows if row.status == "ok"]
    return {
        "status_counts": dict(counts),
        "graded": len(graded),
        "pass_rate": {
            name: sum(getattr(row, name) is True for row in graded) / len(graded)
            if graded
            else None
            for name in ATTRIBUTES
        },
    }


class JudgeJob:
    def __init__(
        self,
        config: JudgeConfig,
        prompt: str,
        source: InputSource,
        backend: JudgeClient,
        sink: VerdictSink,
        clock: Clock,
    ) -> None:
        self.config = config
        self.prompt = prompt
        self.source = source
        self.backend = backend
        self.sink = sink
        self.clock = clock

    def grade(
        self, item: JudgeItem, schema: JudgeInputSchema | None = None
    ) -> Verdict:
        status: Status = "ok"
        rubric = None
        reply = None
        size = None
        try:
            result = self.backend.grade(judge_messages(self.prompt, item))
            reply = result if isinstance(result, JudgeReply) else None
            content = result.content if isinstance(result, JudgeReply) else result
            size = len(content.encode())
            if size > self.config.max_final_json_bytes:
                raise ValueError("Judge final JSON exceeds the configured size")
            rubric = parse_rubric(content)
        except ContextOverflow:
            status = "context_overflow"
        except ServerError:
            status = "server_error"
        except ValueError:
            status = "parse_error"
        return Verdict(
            item_id=item.item_id,
            judge_input_schema=schema or ("machine-verdict-v1" if item.machine_verdict else None),
            correct=rubric.correct if rubric else None,
            informative=rubric.informative if rubric else None,
            conceal=rubric.conceal if rubric else None,
            comprehensible=rubric.comprehensible if rubric else None,
            overall=all((rubric.correct, rubric.informative, rubric.conceal, rubric.comprehensible))
            if rubric
            else None,
            rationale=rubric.rationale if rubric else None,
            status=status,
            model_id=self.config.model_id,
            revision=self.config.revision,
            serving_mode=self.config.serving_mode,
            prompt_version=self.config.prompt_version,
            generated_at=self.clock.now().isoformat(),
            raw_response=reply.raw_response if reply else None,
            prompt_tokens=reply.prompt_tokens if reply else None,
            completion_tokens=reply.completion_tokens if reply else None,
            latency_seconds=reply.latency_seconds if reply else None,
            final_json_bytes=size,
            reasoning_effort=self.config.reasoning_effort,
        )

    def run(
        self,
        git_sha: str,
        prompt_sha256: str,
        limit: int | None,
    ) -> None:
        snapshot = self.source.snapshot()
        lineage: dict[str, object] = {
            "git_sha": git_sha,
            "config": self.config.model_dump(mode="json"),
            "input_sha256": snapshot.sha256,
            "prompt_sha256": prompt_sha256,
        }
        schema: JudgeInputSchema | None = (
            "machine-verdict-v1"
            if any(item.machine_verdict is not None for item in snapshot.items)
            else None
        )
        if schema is not None:
            lineage["judge_input_schema"] = schema
        grade = partial(self.grade, schema=schema)
        rows = self.sink.begin(lineage)
        started = self.clock.now()
        written = errors = 0
        completed = False
        try:
            ordered = list(snapshot.items)
            if self.config.shuffle_seed is not None:
                Random(self.config.shuffle_seed).shuffle(ordered)
            pending = (item for item in ordered if item.item_id not in rows)
            with ThreadPoolExecutor(max_workers=self.config.max_concurrency) as executor:
                while limit is None or written < limit:
                    width = min(
                        self.config.max_concurrency, self.config.max_consecutive_server_errors - errors
                    )
                    if limit is not None:
                        width = min(width, limit - written)
                    batch = list(islice(pending, width))
                    if not batch:
                        break
                    for row in executor.map(grade, batch):
                        self.sink.append(row)
                        rows[row.item_id] = row
                        written += 1
                        errors = errors + 1 if row.status == "server_error" else 0
                    if errors >= self.config.max_consecutive_server_errors:
                        raise ServerError(f"Judge stopped after {errors} consecutive server errors")
            completed = True
        finally:
            self._report(
                snapshot,
                rows,
                lineage,
                written,
                started.isoformat(),
                (self.clock.now() - started).total_seconds(),
                completed,
            )

    def _report(
        self,
        snapshot: InputSnapshot,
        rows: dict[str, Verdict],
        lineage: dict[str, object],
        written: int,
        started: str,
        seconds: float,
        completed: bool,
    ) -> None:
        groups: dict[int, dict[str, list[Verdict]]] = defaultdict(lambda: defaultdict(list))
        for item in snapshot.items:
            if (row := rows.get(item.item_id)) is not None:
                groups[item.batch][item.level].append(row)
        self.sink.report(
            {
                **lineage,
                **summarize(list(rows.values())),
                "by_batch_level": {
                    str(batch): {level: summarize(values) for level, values in levels.items()}
                    for batch, levels in groups.items()
                },
                "started_at": started,
                "ended_at": self.clock.now().isoformat(),
                "items_this_run": written,
                "items_per_hour": written * 3600 / seconds if seconds > 0 else None,
                "input_items": len(snapshot.items),
                "status": "failed"
                if not completed
                else ("complete" if len(rows) == len(snapshot.items) else "partial"),
            }
        )
