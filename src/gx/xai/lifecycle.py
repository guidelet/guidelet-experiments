"""Resumable attribution lifecycle with group-first execution."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from typing import Literal, final

from gx.hintdata.teacher.prompt import TeacherPrompts, diagnostic_json
from gx.modules.m2_pilot.parsers import parse_diagnostic_json
from gx.validation import StrictModel

from .attribution import Attribution, AttributionInput, Contribution, attributor_registry
from .config import DiagnosisCapture, Item, Originals, RunConfig, SmokePlan, Telemetry
from .evaluation import CodeComparison, GroupEvaluation, code_evaluation, group_evaluation
from .ports import Checkpoints, Runtime, close_enough
from .prompt import Prompt, group_registry, line_units, perturbation_registry
from .scoring import SequenceScorer, SpanError


class GroupRow(StrictModel):
    """Durable group phase result, including span exclusions."""

    item_id: str
    status: Literal["ok", "span_error"]
    error: str | None = None
    full: float | None = None
    hint: str | None = None
    scores: GroupEvaluation | None = None
    methods: dict[str, dict[str, Contribution]] | None = None
    gradient_lines: dict[int, Contribution] | None = None
    gradient_tokens: tuple[float, ...] | None = None


class CodeRow(StrictModel):
    """Durable supplemental code phase result."""

    item_id: str
    units: tuple[tuple[int, ...], ...]
    scores: dict[int, Contribution]
    evaluations: dict[str, dict[int, CodeComparison]]


@dataclass(frozen=True)
class Outcome:
    """Results of the primary and the budget-dependent supplemental phases."""

    groups: tuple[GroupRow, ...]
    code: tuple[CodeRow, ...]
    smoke: SmokePlan | None


class RunLifecycle(ABC):
    """Own the phase ordering, resume checks and measurement gate."""

    def __init__(
        self,
        config: RunConfig,
        store: Checkpoints,
        runtime: Runtime,
        prompts: TeacherPrompts,
        fingerprint: str,
        runtime_fingerprint: str,
        item_lengths: Mapping[str, int] | None = None,
    ) -> None:
        self.config = config
        self.store = store
        self.runtime = runtime
        self.prompts = prompts
        self.scorer = SequenceScorer(runtime)
        self.fingerprint = fingerprint
        self.runtime_fingerprint = runtime_fingerprint
        self.item_lengths = dict(item_lengths) if item_lengths is not None else None
        registry = group_registry()
        self.groups = {name: registry.get(name) for name in config.groups}

    @final
    def run(
        self,
        items: Sequence[Item],
        originals: Mapping[str, Originals],
        plan: SmokePlan | None,
    ) -> Outcome:
        """Process all eligible groups before any code work."""
        if plan is not None and (
            plan.fingerprint != self.fingerprint or plan.group_hours > self.config.gpu_hours
        ):
            raise ValueError("Smoke plan does not authorize this run within the GPU budget")
        smoke = self.config.mode == "smoke"
        group_rows: list[GroupRow] = []
        measurements: dict[str, Telemetry] = {}
        for item in items:
            self.runtime.measure_start()
            original = self._original(item, originals)
            group_rows.append(self._groups(item, original))
            measurements[item.item_id] = self.runtime.measure_stop()
        if smoke and any(row.status != "ok" for row in group_rows):
            raise ValueError("All three smoke items must pass scoring and gradient checks")
        by_id = {row.item_id: row for row in group_rows}
        code_rows: list[CodeRow] = []
        samples: dict[str, tuple[Telemetry, Telemetry]] = {}
        if plan is None or plan.run_code:
            for item in items:
                row = by_id[item.item_id]
                if row.status == "ok":
                    self.runtime.measure_start()
                    code_rows.append(self._code(item, row, originals))
                    samples[item.item_id] = (
                        measurements[item.item_id],
                        self.runtime.measure_stop(),
                    )
        return Outcome(tuple(group_rows), tuple(code_rows), self._plan(samples) if smoke else plan)

    def _plan(self, samples: dict[str, tuple[Telemetry, Telemetry]]) -> SmokePlan:
        count = self.config.expected_items
        smoke_seconds = sum(group.seconds + code.seconds for group, code in samples.values())
        if (
            self.item_lengths is not None
            and len(self.item_lengths) == count
            and all(item_id in self.item_lengths for item_id in samples)
        ):
            anchors = sorted(
                (self.item_lengths[item_id], row[0].seconds, row[0].seconds + row[1].seconds)
                for item_id, row in samples.items()
            )
            xs = [point[0] for point in anchors]
            group_ys = [point[1] for point in anchors]
            total_ys = [point[2] for point in anchors]
            group = (
                smoke_seconds
                + sum(_interpolate(length, xs, group_ys) for length in self.item_lengths.values())
            ) / 3600
            total = (
                smoke_seconds
                + sum(_interpolate(length, xs, total_ys) for length in self.item_lengths.values())
            ) / 3600
        else:
            # Conservative extrapolation from the slowest of the measured lengths.
            group = (smoke_seconds + max(row[0].seconds for row in samples.values()) * count) / 3600
            total = (
                smoke_seconds
                + max(row[0].seconds + row[1].seconds for row in samples.values()) * count
            ) / 3600
        return SmokePlan(
            fingerprint=self.fingerprint,
            group_hours=group,
            total_hours=total,
            run_code=total <= self.config.gpu_hours,
            samples=samples,
        )

    def _original(self, item: Item, originals: Mapping[str, Originals]) -> Originals:
        cached = self.store.get_original(item.item_id)
        supplied = originals.get(item.item_id)
        if cached is not None and supplied is not None and cached != supplied:
            raise ValueError(f"Conflicting original generation for {item.item_id}")
        current = cached or supplied
        if current is None:
            current = self.generate(item)
        if current.runtime_sha256 != self.runtime_fingerprint:
            raise ValueError(f"Original runtime mismatch for {item.item_id}")
        if _digest(self._prompt(item, current.diagnosis_ids).render()) != current.prompt_sha256:
            raise ValueError(f"Original L2 prompt mismatch for {item.item_id}")
        if cached is None:
            self.store.save_original(current)
        return current

    def _prompt(self, item: Item, ids: tuple[int, ...]) -> Prompt:
        parsed = parse_diagnostic_json(self.runtime.decode(ids))
        record, issue = "null", "null"
        if parsed is not None:
            record = diagnostic_json(parsed.model_dump())
            issue = f"{parsed.issue_id}: {parsed.relevant_region}"
        return Prompt(self.prompts, self.runtime, item.sample, record, issue, self.groups)

    def _groups(self, item: Item, original: Originals) -> GroupRow:
        cached = self.store.read("groups", item.item_id)
        if cached is not None and self.config.mode != "smoke":
            return GroupRow.model_validate_json(cached)
        try:
            if original.hint_truncated:
                raise SpanError("Hint generation reached the token limit")
            if original.diagnosis_truncated:
                raise SpanError("Diagnosis generation reached the token limit")
            target = self.scorer.target(original.hint_ids)
        except SpanError as error:
            row = GroupRow(item_id=item.item_id, status="span_error", error=str(error))
        else:
            prompt = self._prompt(item, original.diagnosis_ids)
            if self.config.mode == "smoke":
                self._parity(prompt, original)
            inputs = AttributionInput(
                prompt, self.scorer, target, self.scorer.score(prompt.render(), target)
            )
            row = self.attribute_groups(item, inputs)
        if cached is None:
            self.store.write("groups", item.item_id, row.model_dump_json())
        return row

    def _code(self, item: Item, row: GroupRow, originals: Mapping[str, Originals]) -> CodeRow:
        cached = self.store.read("code", item.item_id)
        if cached is not None and self.config.mode != "smoke":
            return CodeRow.model_validate_json(cached)
        original = self._original(item, originals)
        if row.full is None:
            raise ValueError("Missing full score for successful group phase")
        inputs = AttributionInput(
            self._prompt(item, original.diagnosis_ids),
            self.scorer,
            self.scorer.target(original.hint_ids),
            row.full,
        )
        code = self.attribute_code(item, row, inputs)
        if cached is None:
            self.store.write("code", item.item_id, code.model_dump_json())
        return code

    def _parity(self, prompt: Prompt, original: Originals) -> None:
        target = self.scorer.target(original.hint_ids)
        ids, indices = self.scorer.sequence(self.runtime.encode(prompt.render()), target)
        positions = tuple(sorted({indices[0], indices[len(indices) // 2], indices[-1]}))
        whole = self.runtime.log_probs(ids, positions)
        step = [
            self.runtime.log_probs(ids[: position + 1], (position,))[0] for position in positions
        ]
        if not close_enough(whole, step, self.config.parity_tolerance):
            raise ValueError("Teacher-forcing parity exceeds configured tolerance")

    @abstractmethod
    def generate(self, item: Item) -> Originals:
        """Capture the two original generations for this item."""

    @abstractmethod
    def attribute_groups(self, item: Item, inputs: AttributionInput) -> GroupRow:
        """Process the primary attribution and evaluation pass."""

    @abstractmethod
    def attribute_code(self, item: Item, row: GroupRow, inputs: AttributionInput) -> CodeRow:
        """Process the supplemental code pass after group completion."""


class XaiRun(RunLifecycle):
    """Two-turn M2 L2 generation and signed attribution."""

    def generate(self, item: Item) -> Originals:
        """Generate a diagnosis once and then generate its original L2 hint."""
        record = self.store.read("diagnosis", item.item_id)
        if record is None:
            messages = self.prompts.build(item.sample, "diagnosis")
            generated = self.runtime.generate(
                self.runtime.render(messages), self.config.max_new_tokens
            )
            diagnosis = DiagnosisCapture(ids=generated.ids, truncated=generated.truncated)
            self.store.write("diagnosis", item.item_id, diagnosis.model_dump_json())
        else:
            diagnosis = DiagnosisCapture.model_validate_json(record)
        prompt = self._prompt(item, diagnosis.ids).render()
        hint = self.runtime.generate(prompt, self.config.max_new_tokens)
        return Originals(
            item_id=item.item_id,
            diagnosis_ids=diagnosis.ids,
            hint_ids=hint.ids,
            prompt_sha256=_digest(prompt),
            runtime_sha256=self.runtime_fingerprint,
            diagnosis_truncated=diagnosis.truncated,
            hint_truncated=hint.truncated,
        )

    def attribute_groups(self, item: Item, inputs: AttributionInput) -> GroupRow:
        """Rank by occlusion and gradient, then score independent deletion masks."""
        strategy = perturbation_registry(self.config.placeholder).get("placeholder")
        registry = attributor_registry(strategy, (), "")
        results: dict[str, Attribution] = {
            name: registry.get(name).attribute(inputs)
            for name in ("group_occlusion", "grad_x_input")
        }
        gradient = results["grad_x_input"]
        return GroupRow(
            item_id=item.item_id,
            status="ok",
            full=inputs.full,
            hint=inputs.target.hint,
            scores=group_evaluation(inputs, results),
            methods={name: dict(value.groups) for name, value in results.items()},
            gradient_lines=dict(gradient.lines),
            gradient_tokens=gradient.tokens,
        )

    def attribute_code(self, item: Item, row: GroupRow, inputs: AttributionInput) -> CodeRow:
        """Evaluate code occlusion and gradient ranks on the same code units."""
        units = line_units(item.sample.code, self.config.code_unit_limit)
        placeholder = perturbation_registry(self.config.placeholder).get("placeholder")
        comment = self.config.line_comments[item.sample.language]
        strategy = attributor_registry(placeholder, units, comment).get("line_occlusion")
        scores = dict(strategy.attribute(inputs).lines)
        gradient = row.gradient_lines or {}
        keys: dict[str, Callable[[tuple[int, ...]], float]] = {
            "line_occlusion": lambda unit: scores[unit[0]].total,
            "grad_x_input": lambda unit: sum(gradient[line].total for line in unit),
        }
        evaluations = {
            name: code_evaluation(
                inputs,
                sorted(units, key=lambda unit: (-key(unit), unit[0])),
                self.config.code_random_sets,
                self.config.seed,
            )
            for name, key in keys.items()
        }
        return CodeRow(item_id=item.item_id, units=units, scores=scores, evaluations=evaluations)


def _interpolate(value: int, xs: Sequence[int], ys: Sequence[float]) -> float:
    if value <= xs[0]:
        return ys[0]
    if value >= xs[-1]:
        return ys[-1]
    for index in range(len(xs) - 1):
        low, high = xs[index], xs[index + 1]
        if low <= value <= high:
            if high == low:
                return max(ys[index], ys[index + 1])
            ratio = (value - low) / (high - low)
            return ys[index] + ratio * (ys[index + 1] - ys[index])
    return ys[-1]


def _digest(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()
