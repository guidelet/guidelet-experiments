import os
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import groupby
from pathlib import Path
from typing import Protocol

from gx.baseline.types import Problem
from gx.hintdata.judge.models import Reference
from gx.hintdata.teacher.adapters import atomic_write
from gx.modules.m2_pilot.parsers import (
    default_output_parser_registry,
    default_system_role_registry,
    parse_diagnostic_json,
    parse_hint_json,
)
from gx.modules.m2_pilot.prompts import (
    ProblemEvidence,
    PromptTemplates,
    build_diagnose_variables,
    build_hint_variables,
    render_template,
)
from gx.ports import Clock
from gx.registry import Registry
from gx.validation import StrictModel

from .plan import Candidate, Condition, ConditionName, Sampling, SweepConfig, SweepUnit


@dataclass(frozen=True)
class Completion:
    content: str
    reasoning: str
    seconds: float
    tokens: int
    truncated: bool = False


class Generator(Protocol):
    @property
    def load_seconds(self) -> float: ...

    @property
    def peak_vram_mib(self) -> int: ...

    def complete(
        self,
        messages: Sequence[dict[str, str]],
        sampling: Sampling,
        seed: int,
        limit: int,
    ) -> Completion: ...


class Serving(Protocol):
    def open(self, candidate: Candidate) -> AbstractContextManager[Generator]: ...


@dataclass(frozen=True)
class Example:
    problem: Problem
    evidence: ProblemEvidence
    reference: Reference


class Result(StrictModel):
    model_id: str
    revision: str
    serving_mode: str
    prompt_version: str
    generated_at: str
    condition: ConditionName
    problem_id: str
    seed: int
    status: str
    hint: str | None
    latency_seconds: float
    completion_tokens: int
    tokens_per_second: float
    load_seconds: float
    peak_vram_mib: int
    truncated_calls: int
    total_calls: int

    def key(self) -> tuple[str, str, str, int]:
        return self.model_id, self.condition, self.problem_id, self.seed


class ResultSink(Protocol):
    def begin(self, lineage: str) -> set[tuple[str, str, str, int]]: ...

    def append(self, result: Result) -> None: ...


class JsonlResults:
    """Call under an exclusive output lock for the duration of the run."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.path = directory / "generated.jsonl"

    def begin(self, lineage: str) -> set[tuple[str, str, str, int]]:
        identity = self.directory / "generation_lineage.json"
        if identity.exists():
            if identity.read_text(encoding="utf-8") != lineage:
                raise ValueError("Sweep resume requires the same lineage")
        elif self.path.exists():
            raise ValueError("Existing results lack sweep lineage")
        else:
            atomic_write(identity, (lineage,))
        seen: set[tuple[str, str, str, int]] = set()
        if not self.path.exists():
            return seen
        with self.path.open("rb+") as stream:
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    stream.truncate(stream.tell() - len(line))
                    stream.flush()
                    os.fsync(stream.fileno())
                    break
                key = Result.model_validate_json(line, strict=True).key()
                if key in seen:
                    raise ValueError(f"Duplicate sweep key {key}")
                seen.add(key)
        return seen

    def append(self, result: Result) -> None:
        with self.path.open("ab") as stream:
            stream.write((result.model_dump_json() + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())


class SweepRunner:
    def __init__(self, serving: Serving, templates: PromptTemplates, clock: Clock) -> None:
        self.serving = serving
        self.templates = templates
        self.clock = clock

    def run(
        self,
        models: Registry[Candidate],
        config: SweepConfig,
        schedule: Sequence[SweepUnit],
        inputs: dict[str, Example],
        results: ResultSink,
        lineage: str,
        should_stop: Callable[[], bool],
    ) -> None:
        seen = results.begin(lineage)
        conditions = {condition.name: condition for condition in config.conditions}
        pending = (
            unit
            for unit in schedule
            if (unit.model_id, unit.condition, unit.problem_id, unit.seed) not in seen
        )
        for model_id, units in groupby(pending, key=lambda unit: unit.model_id):
            if should_stop():
                return
            model = models.get(model_id)
            with self.serving.open(model) as generator:
                for unit in units:
                    if should_stop():
                        return
                    results.append(
                        self._generate(
                            generator,
                            model,
                            config,
                            conditions[unit.condition],
                            inputs[unit.problem_id],
                            unit,
                        )
                    )

    def _generate(
        self,
        generator: Generator,
        model: Candidate,
        config: SweepConfig,
        condition: Condition,
        example: Example,
        unit: SweepUnit,
    ) -> Result:
        evidence = example.evidence if condition.include_failing_test else None
        parser = default_output_parser_registry().get(model.output_parser)
        role = default_system_role_registry().get(model.system_role_mode)
        sampling = condition.sampling or model.card_sampling
        completions: list[Completion] = []

        def complete(system: str, user: str, variables: dict[str, str], stage: str) -> str:
            _, messages = role.build_messages(
                render_template(system, variables),
                render_template(user, variables),
            )
            seed = (
                unit.seed
                if stage == "hint"
                else int.from_bytes(sha256(f"{unit.seed}:{stage}".encode()).digest()[:4])
            )
            budget = config.max_tokens
            if budget is None:
                raise ValueError("Sweep generation budget must be locked")
            reply = generator.complete(messages, sampling, seed, budget)
            completions.append(reply)
            return parser.parse(reply.content, reply.reasoning).content

        diagnose = build_diagnose_variables(example.problem, evidence)
        records = [
            parse_diagnostic_json(
                complete(
                    self.templates.diagnose_system,
                    self.templates.diagnose_user,
                    diagnose,
                    f"diagnosis-{index}",
                )
            )
            for index in range(config.diagnosis_passes)
        ]
        hint = None
        status = "parse_error"
        record = records[-1]
        if record is not None:
            payload = parse_hint_json(
                complete(
                    self.templates.hint_system,
                    self.templates.hint_user,
                    build_hint_variables(example.problem, evidence, record, 2),
                    "hint",
                ),
                config.level,
            )
            if payload is not None:
                hint, status = payload.hint, payload.status
        seconds = sum(row.seconds for row in completions)
        tokens = sum(row.tokens for row in completions)
        return Result.model_validate(
            {
                **asdict(unit),
                "revision": model.revision,
                "serving_mode": f"vllm-{model.serving}",
                "prompt_version": config.prompt_version,
                "generated_at": self.clock.now().isoformat(),
                "status": status,
                "hint": hint,
                "latency_seconds": seconds,
                "completion_tokens": tokens,
                "tokens_per_second": tokens / seconds if seconds else 0.0,
                "load_seconds": generator.load_seconds,
                "truncated_calls": sum(row.truncated for row in completions),
                "total_calls": len(completions),
                "peak_vram_mib": generator.peak_vram_mib,
            }
        )
