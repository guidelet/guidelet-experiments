from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Literal, final

from gx.ports import Clock, Sleeper

from .generate import GenerationTemplate
from .models import LEVELS, STATUSES, AcceptedSample, HintRow, TeacherConfig, Turn
from .ports import ResultSink, SampleSource

JobStatus = Literal["complete", "paused", "failed"]
TURNS: tuple[Turn, ...] = ("diagnosis", *LEVELS)


def job_report(
    config: TeacherConfig,
    rows: Sequence[HintRow],
    written: int,
    git_sha: str,
    prompt_sha: str,
    started: datetime,
    ended: datetime,
    status: JobStatus,
) -> dict[str, object]:
    counts = Counter(row.status for row in rows)
    length_rates: dict[Turn, float | None] = {}
    for turn in TURNS:
        reasons = [row.usage.finish_reason[turn] for row in rows if turn in row.usage.finish_reason]
        length_rates[turn] = reasons.count("length") / len(reasons) if reasons else None
    hours = (ended - started).total_seconds() / 3600
    return {
        "git_sha": git_sha,
        "config": config.model_dump(mode="json"),
        "prompt_sha256": prompt_sha,
        "vllm": {
            "max-model-len": config.serving.max_model_len,
            "max-num-seqs": config.serving.max_num_seqs,
            "kv_tokens": config.serving.kv_tokens,
        },
        "status_counts": {key: counts[key] for key in STATUSES},
        "prompt_tokens": sum(row.usage.prompt_tokens for row in rows),
        "completion_tokens": sum(row.usage.completion_tokens for row in rows),
        "length_rate_by_turn": length_rates,
        "samples_this_run": written,
        "samples_per_hour": written / hours if hours > 0 else None,
        "started_at": started.isoformat(),
        "ended_at": ended.isoformat(),
        "status": status,
    }


class TeacherJob:
    def __init__(
        self,
        config: TeacherConfig,
        generator: GenerationTemplate,
        source: SampleSource,
        sink: ResultSink,
        clock: Clock,
        sleeper: Sleeper,
        paused: Callable[[], bool],
        git_sha: str,
    ) -> None:
        self.config = config
        self.generator = generator
        self.source = source
        self.sink = sink
        self.clock = clock
        self.sleeper = sleeper
        self.paused = paused
        self.git_sha = git_sha

    @final
    def run(self, *, retry_server_errors: bool = False, limit: int | None = None) -> JobStatus:
        started = self.clock.now()
        rows = self.sink.rows()
        seen: set[str] = set()
        failures = 0
        written = 0
        status: JobStatus = "failed"
        workers = self.config.serving.max_num_seqs
        try:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                while not self.paused() and (limit is None or written < limit):
                    width = workers if limit is None else min(workers, limit - written)
                    producer_done = self.source.finished()
                    incoming = self.source.read(width)
                    if not incoming:
                        if producer_done:
                            break
                        self.sleeper.sleep(self.config.poll_seconds)
                        continue

                    batch: list[AcceptedSample] = []
                    for sample in incoming:
                        key = sample.sample_id
                        existing = rows.get(key)
                        if key not in seen and (
                            existing is None
                            or (retry_server_errors and existing.status == "server_error")
                        ):
                            batch.append(sample)
                        seen.add(key)

                    for row in executor.map(self.generator.run, batch):
                        if row.status == "server_error" and self.paused():
                            continue
                        self.sink.write(row)
                        rows[row.sample_id] = row
                        written += 1
                        failures = failures + 1 if row.status == "server_error" else 0
                        if failures > 10:
                            raise RuntimeError("Teacher stopped after 11 consecutive server errors")
            status = "paused" if self.paused() else "complete"
            return status
        finally:
            report = job_report(
                self.config,
                list(rows.values()),
                written,
                self.git_sha,
                self.generator.prompts.sha256,
                started,
                self.clock.now(),
                status,
            )
            self.sink.manifest(report)
