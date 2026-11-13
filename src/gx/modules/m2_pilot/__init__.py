"""MOD-M2-pilot executor: two-step Phase 1 (diagnose -> L1..L4 hints), Phase 2 student repair."""

import json
from collections.abc import Callable, Sequence
from pathlib import Path

from gx.baseline.types import Completion, Generation, Judge, Problem
from gx.framework.metrics import MetricRegistry
from gx.framework.models import ModelRegistry
from gx.framework.paths import safe_filename_component
from gx.framework.runner import ModuleExecutor, ModuleRegistry, ModuleRunSpec, ModuleSpec
from gx.modules.m2_pilot.conditions import (
    ConditionContext,
    ConditionRegistry,
    HintStatus,
    StoredHint,
)
from gx.modules.m2_pilot.grading_export import export_manual_grading_files
from gx.modules.m2_pilot.metrics import compute_m2_pilot_metrics
from gx.modules.m2_pilot.parsers import (
    ChatMessage,
    DiagnosticRecord,
    OutputParserRegistry,
    SystemRoleRegistry,
    contains_code_block,
    extract_student_code,
    parse_diagnostic_json,
    parse_hint_json,
    require_float,
    require_int,
    require_str,
)
from gx.modules.m2_pilot.prompts import (
    ProblemEvidence,
    PromptTemplates,
    build_diagnose_variables,
    build_hint_variables,
    build_student_variables,
    load_prompt_templates,
    render_template,
)
from gx.modules.m2_pilot.sampling import (
    ProblemSplits,
    build_other_problem_pairing,
    split_pilot_problems,
)
from gx.modules.m2_pilot.spec import (
    M2PilotConfig,
    PilotModelEntry,
    parse_m2_pilot_config,
)
from gx.ports import (
    GpuSnapshot,
    Json,
    Metrics,
    ServingInference,
    ServingProvider,
    Storage,
    Tracking,
)
from gx.run import Services

__all__ = [
    "M2PilotExecutor",
    "extract_student_code",
    "make_m2_pilot_spec",
    "register",
]

PoolExecutorFactory = Callable[[ModuleRunSpec, Services, ServingProvider | None], ModuleExecutor]


def _ensure_dir(storage: Storage, path: Path) -> None:
    if not storage.exists(path):
        storage.mkdir(path)


def _write_text_once(storage: Storage, path: Path, value: str) -> None:
    if not storage.exists(path):
        storage.write_text(path, value)


def _diagnostic_path(directory: Path, model_id: str, problem_id: str) -> Path:
    key = f"{safe_filename_component(model_id)}__{safe_filename_component(problem_id)}.json"
    return directory / "artifact" / "diagnostics" / key


def _hint_path(directory: Path, model_id: str, problem_id: str, level: int) -> Path:
    key = f"{safe_filename_component(model_id)}__{safe_filename_component(problem_id)}__L{level}.json"
    return directory / "artifact" / "hints" / key


def _evidence_path(directory: Path, problem_id: str) -> Path:
    return directory / "artifact" / "evidence" / f"{safe_filename_component(problem_id)}.json"


def _build_generation(
    entry: PilotModelEntry,
    seed: int,
    messages: list[ChatMessage],
) -> Generation:
    gen = entry.generation
    ctx = entry.model_id
    return Generation(
        temperature=require_float(gen, "temperature", context=ctx),
        top_p=require_float(gen, "top_p", context=ctx),
        top_k=require_int(gen, "top_k", context=ctx),
        repetition_penalty=require_float(gen, "repetition_penalty", context=ctx),
        max_tokens=require_int(gen, "max_tokens", context=ctx),
        seed=seed,
        chat_template_kwargs=entry.chat_template_kwargs,
        messages=messages,
    )


def _render_pair(
    role_reg: SystemRoleRegistry,
    mode: str,
    sys_tpl: str,
    user_tpl: str,
    variables: dict[str, str],
) -> tuple[str, list[ChatMessage]]:
    sys_txt = render_template(sys_tpl, variables)
    user_txt = render_template(user_tpl, variables)
    return role_reg.get(mode).build_messages(sys_txt, user_txt)


class M2PilotExecutor:
    """Executes diagnose, sequential hint levels L1..L4, student repair, and evaluation."""

    def __init__(
        self,
        services: Services,
        serving_provider: ServingProvider,
        judge: Judge,
        metric_registry: MetricRegistry,
        *,
        prompts_dir: Path,
        condition_registry: ConditionRegistry,
        output_parser_registry: OutputParserRegistry,
        system_role_registry: SystemRoleRegistry,
        model_registry: ModelRegistry | None = None,
    ) -> None:
        self.services = services
        self.serving_provider = serving_provider
        self.judge = judge
        self.metric_registry = metric_registry
        self.model_registry = model_registry
        self.prompts_dir = prompts_dir
        self.condition_registry = condition_registry
        self.parser_registry = output_parser_registry
        self.role_registry = system_role_registry
        self._config: M2PilotConfig | None = None
        self._templates_cache: dict[str, PromptTemplates] = {}
        self._models_by_key: dict[tuple[str, str], PilotModelEntry] = {}
        self._problems_by_id: dict[str, Problem] = {}
        self._selected_problems: tuple[Problem, ...] = ()
        self._evidences: dict[str, ProblemEvidence] = {}
        self._verdict_mismatches: list[dict[str, str]] = []
        self._diagnoses: dict[tuple[str, str], tuple[str, DiagnosticRecord | None]] = {}
        self._hints_by_key: dict[tuple[str, str, int], StoredHint] = {}
        self._other_pairing: dict[str, str] = {}
        self._model_gpu_snapshots: dict[str, GpuSnapshot] = {}

    def _get_config(self, spec: ModuleRunSpec) -> M2PilotConfig:
        if self._config is None:
            self._config = parse_m2_pilot_config(
                spec,
                model_registry=self.model_registry,
                condition_registry=self.condition_registry,
                output_parser_registry=self.parser_registry,
                system_role_registry=self.role_registry,
            )
            self._models_by_key = {
                **{("hint", m.model_id): m for m in self._config.hint_models},
                **{("student", m.model_id): m for m in self._config.student_models},
            }
        return self._config

    def _get_templates(self, prompt_version: str) -> PromptTemplates:
        if prompt_version not in self._templates_cache:
            self._templates_cache[prompt_version] = load_prompt_templates(
                self.prompts_dir, prompt_version
            )
        return self._templates_cache[prompt_version]

    def _load_dataset_problems(self, spec: ModuleRunSpec, config: M2PilotConfig) -> list[Problem]:
        if spec.dataset_path:
            dataset_dir = Path(spec.dataset_path)
        elif config.dataset_repo and config.dataset_revision:
            dataset_dir = self.services.hub.snapshot(config.dataset_repo, config.dataset_revision)
        else:
            raise ValueError(
                "m2_pilot requires (dataset_repo and dataset_revision) or dataset_path"
            )
        raw_text = (dataset_dir / "problems.json").read_text(encoding="utf-8")
        return [Problem.model_validate(item) for item in json.loads(raw_text)]

    def _ensure_problem_evidences(
        self,
        selected: Sequence[Problem],
        directory: Path,
    ) -> None:
        _ensure_dir(self.services.storage, directory / "artifact" / "evidence")
        mismatches: list[dict[str, str]] = []
        for prob in selected:
            ev_path = _evidence_path(directory, prob.id)
            if self.services.storage.exists(ev_path):
                ev = ProblemEvidence.model_validate(self.services.storage.read_json(ev_path))
            else:
                ev = self._evaluate_problem_evidence(prob)
                _write_text_once(
                    self.services.storage, ev_path, json.dumps(ev.model_dump(), indent=2)
                )
            self._evidences[prob.id] = ev
            if ev.mismatch:
                mismatches.append(
                    {
                        "problem_id": prob.id,
                        "source_verdict": prob.source_verdict,
                        "dataset_verdict": ev.dataset_verdict,
                        "rejudged_verdict": ev.rejudged_verdict,
                    }
                )
        self._verdict_mismatches = mismatches
        mismatch_path = directory / "artifact" / "verdict_mismatch.json"
        _write_text_once(
            self.services.storage,
            mismatch_path,
            json.dumps({"count": len(mismatches), "mismatches": mismatches}, indent=2),
        )

    def _evaluate_problem_evidence(self, prob: Problem) -> ProblemEvidence:
        if prob.verdict is None:
            raise ValueError(f"Problem {prob.id!r} missing required dataset verdict")
        judgment = self.judge.evaluate(prob, prob.incorrect_code, prob.language)
        test = judgment.failing_test or prob.failing_test
        dataset_verdict = prob.verdict
        rejudged = judgment.verdict
        return ProblemEvidence(
            problem_id=prob.id,
            dataset_verdict=dataset_verdict,
            rejudged_verdict=rejudged,
            failing_input=test.input if test is not None else "",
            expected_output=test.output if test is not None else "",
            actual_output=judgment.actual or "",
            mismatch=(rejudged != dataset_verdict),
        )

    def _write_selected_problems_artifact(
        self,
        directory: Path,
        config: M2PilotConfig,
        total_dataset: int,
        selected: Sequence[Problem],
        splits: ProblemSplits,
    ) -> None:
        verdict_counts = {
            v: sum(1 for p in selected if p.verdict == v) for v in ("TLE", "RE", "WA")
        }
        payload = {
            "dataset_repo": config.dataset_repo,
            "dataset_revision": config.dataset_revision,
            "split": config.split,
            "sample_seed": config.sample_seed,
            "pair_seed": config.pair_seed,
            "total_dataset": total_dataset,
            "total_selected": len(selected),
            "verdict_counts": verdict_counts,
            "problem_ids": [p.id for p in selected],
            "splits": {
                "pilot": [p.id for p in splits.pilot],
                "tune": [p.id for p in splits.tune],
            },
        }
        art = directory / "artifact"
        _ensure_dir(self.services.storage, art)
        _write_text_once(
            self.services.storage, art / "selected_problems.json", json.dumps(payload, indent=2)
        )

    def _acquire_server(self, model_id: str) -> ServingInference:
        server = self.serving_provider.acquire(model_id)
        snap = server.start_gpu_snapshot
        if snap is not None and model_id not in self._model_gpu_snapshots:
            self._model_gpu_snapshots[model_id] = snap
        return server

    def load_units(self, spec: ModuleRunSpec, directory: Path) -> Sequence[Json]:
        config = self._get_config(spec)
        all_problems = self._load_dataset_problems(spec, config)
        splits = split_pilot_problems(all_problems, config.sample_seed, wa_count=config.wa_sample_count)
        split_probs = splits.pilot if config.split == "pilot" else splits.tune
        selected = (
            split_probs[: config.max_problems]
            if config.max_problems is not None
            else split_probs
        )
        self._selected_problems = selected
        self._problems_by_id = {p.id: p for p in selected}
        if "other_problem_hint" in config.conditions:
            self._other_pairing = build_other_problem_pairing(
                [p.id for p in selected], config.pair_seed
            )
        else:
            self._other_pairing = {}
        self._write_selected_problems_artifact(
            directory, config, len(all_problems), selected, splits
        )
        self._ensure_problem_evidences(selected, directory)
        return self._build_unit_schedule(config, selected)

    def _build_unit_schedule(
        self, config: M2PilotConfig, selected: Sequence[Problem]
    ) -> list[Json]:
        units: list[Json] = []
        for entry in config.hint_models:
            for prob in selected:
                units.append(
                    {
                        "unit_id": f"diagnose|{entry.model_id}|{prob.id}",
                        "phase": "diagnose",
                        "model_id": entry.model_id,
                        "problem_id": prob.id,
                        "level": 0,
                        "condition": "diagnose",
                        "sample_index": 0,
                    }
                )
                for lvl in config.levels:
                    units.append(
                        {
                            "unit_id": f"hint|{entry.model_id}|{prob.id}|L{lvl}",
                            "phase": "hint",
                            "model_id": entry.model_id,
                            "problem_id": prob.id,
                            "level": lvl,
                            "condition": f"hint:{entry.model_id}:L{lvl}",
                            "sample_index": 0,
                        }
                    )
        for entry in config.student_models:
            for prob in selected:
                for cond in config.conditions:
                    for idx in range(config.k):
                        units.append(
                            {
                                "unit_id": f"student|{entry.model_id}|{prob.id}|{cond}|{idx}",
                                "phase": "student",
                                "model_id": entry.model_id,
                                "problem_id": prob.id,
                                "level": 0,
                                "condition": cond,
                                "sample_index": idx,
                            }
                        )
        return units

    def _load_diagnosis(
        self, directory: Path, model_id: str, problem_id: str
    ) -> tuple[str, DiagnosticRecord | None]:
        key = (model_id, problem_id)
        if key in self._diagnoses:
            return self._diagnoses[key]
        path = _diagnostic_path(directory, model_id, problem_id)
        if not self.services.storage.exists(path):
            raise FileNotFoundError(f"Missing diagnosis artifact for {key}: {path}")
        raw = self.services.storage.read_json(path)
        status = require_str(raw, "status", non_empty=True, context=str(path))
        if status not in {"supported", "uncertain", "invalid_output"}:
            raise ValueError(f"Invalid diagnosis status {status!r} in {path}")
        if "diagnostic_record" not in raw:
            raise ValueError(f"Missing required key 'diagnostic_record' in unit {path}")
        rec_raw = raw["diagnostic_record"]
        if rec_raw is None:
            rec = None
        elif isinstance(rec_raw, dict):
            rec = DiagnosticRecord.model_validate(rec_raw)
        else:
            raise ValueError(f"Invalid 'diagnostic_record' type in {path}")
        self._diagnoses[key] = (status, rec)
        return status, rec

    def _preload_hints_for_problem(
        self, config: M2PilotConfig, directory: Path, problem_id: str
    ) -> None:
        for entry in config.hint_models:
            for lvl in config.levels:
                key = (entry.model_id, problem_id, lvl)
                if key in self._hints_by_key:
                    continue
                path = _hint_path(directory, entry.model_id, problem_id, lvl)
                if not self.services.storage.exists(path):
                    continue
                payload = self.services.storage.read_json(path)
                raw_st = require_str(payload, "hint_status", non_empty=True, context=str(path))
                st: HintStatus
                if raw_st == "ok":
                    st = "ok"
                elif raw_st == "insufficient_evidence":
                    st = "insufficient_evidence"
                elif raw_st == "invalid_output":
                    st = "invalid_output"
                else:
                    raise ValueError(f"Invalid hint_status {raw_st!r} in {path}")
                self._hints_by_key[key] = StoredHint(
                    status=st,
                    reason=require_str(payload, "reason", non_empty=True, context=str(path)),
                    hint=require_str(payload, "hint", context=str(path)),
                    finish_reason=require_str(payload, "finish_reason", context=str(path)),
                )

    def _ensure_hints_loaded(self, config: M2PilotConfig, directory: Path) -> None:
        for prob in self._selected_problems:
            self._preload_hints_for_problem(config, directory, prob.id)

    def _run_diagnose_unit(self, unit: Json, config: M2PilotConfig, directory: Path) -> Json:
        model_id = require_str(unit, "model_id", non_empty=True)
        problem_id = require_str(unit, "problem_id", non_empty=True)
        entry = self._models_by_key[("hint", model_id)]
        prompt_ver = entry.prompt_version or config.prompt_version
        templates = self._get_templates(prompt_ver)
        prob = self._problems_by_id[problem_id]
        prompt_text, msgs = _render_pair(
            self.role_registry,
            entry.system_role_mode,
            templates.diagnose_system,
            templates.diagnose_user,
            build_diagnose_variables(prob, self._evidences[problem_id]),
        )
        seed = require_int(entry.generation, "seed", context=model_id)
        comp = self._acquire_server(model_id).generate(
            prompt_text, _build_generation(entry, seed, msgs)
        )
        parsed = self.parser_registry.get(entry.output_parser).parse(
            comp.text, api_reasoning=comp.reasoning
        )
        record = parse_diagnostic_json(parsed.content) if parsed.valid else None
        status = record.status if record is not None else "invalid_output"
        rec_dict = record.model_dump() if record is not None else None
        self._diagnoses[(model_id, problem_id)] = (status, record)
        row: Json = {
            "unit_id": require_str(unit, "unit_id", non_empty=True),
            "phase": "diagnose",
            "model_id": model_id,
            "problem_id": problem_id,
            "status": status,
            "diagnostic_record": rec_dict,
            "raw_text": comp.text,
            "reasoning": parsed.reasoning,
            "finish_reason": comp.finish_reason,
            "prompt_tokens": 0,
            "completion_tokens": comp.tokens,
            "tokens": comp.tokens,
            "seconds": comp.seconds,
            "peak_vram_mib": comp.peak_vram_mib,
        }
        diag_path = _diagnostic_path(directory, model_id, problem_id)
        _ensure_dir(self.services.storage, diag_path.parent)
        _write_text_once(
            self.services.storage, diag_path, json.dumps(row, ensure_ascii=False, indent=2)
        )
        return row

    def _record_skipped_hint(
        self,
        unit: Json,
        diag_status: str,
        prompt_ver: str,
        directory: Path,
    ) -> Json:
        model_id = require_str(unit, "model_id", non_empty=True)
        problem_id = require_str(unit, "problem_id", non_empty=True)
        level = require_int(unit, "level")
        st: HintStatus = (
            "insufficient_evidence" if diag_status == "uncertain" else "invalid_output"
        )
        reason = "refused" if diag_status == "uncertain" else "invalid_diagnosis"
        self._hints_by_key[(model_id, problem_id, level)] = StoredHint(
            status=st, reason=reason, hint="", finish_reason="skipped_uncertain"
        )
        row: Json = {
            "unit_id": require_str(unit, "unit_id", non_empty=True),
            "phase": "hint",
            "model_id": model_id,
            "problem_id": problem_id,
            "level": level,
            "prompt_version": prompt_ver,
            "hint_status": st,
            "reason": reason,
            "hint": "",
            "has_code_block": False,
            "finish_reason": "skipped_uncertain",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "tokens": 0,
            "seconds": 0.0,
            "peak_vram_mib": 0.0,
        }
        hint_path = _hint_path(directory, model_id, problem_id, level)
        _ensure_dir(self.services.storage, hint_path.parent)
        _write_text_once(
            self.services.storage, hint_path, json.dumps(row, ensure_ascii=False, indent=2)
        )
        return row

    def _run_hint_unit(self, unit: Json, config: M2PilotConfig, directory: Path) -> Json:
        model_id = require_str(unit, "model_id", non_empty=True)
        problem_id = require_str(unit, "problem_id", non_empty=True)
        level = require_int(unit, "level")
        entry = self._models_by_key[("hint", model_id)]
        prompt_ver = entry.prompt_version or config.prompt_version
        diag_status, diag_rec = self._load_diagnosis(directory, model_id, problem_id)
        if diag_status != "supported" or diag_rec is None:
            return self._record_skipped_hint(unit, diag_status, prompt_ver, directory)
        templates = self._get_templates(prompt_ver)
        prob = self._problems_by_id[problem_id]
        prompt_text, msgs = _render_pair(
            self.role_registry,
            entry.system_role_mode,
            templates.hint_system,
            templates.hint_user,
            build_hint_variables(prob, self._evidences[problem_id], diag_rec, level),
        )
        seed = require_int(entry.generation, "seed", context=model_id) + level
        comp = self._acquire_server(model_id).generate(
            prompt_text, _build_generation(entry, seed, msgs)
        )
        parsed = self.parser_registry.get(entry.output_parser).parse(
            comp.text, api_reasoning=comp.reasoning
        )
        payload = parse_hint_json(parsed.content, f"L{level}") if parsed.valid else None
        st, reason, hint_text = _classify_hint_payload(payload)
        self._hints_by_key[(model_id, problem_id, level)] = StoredHint(
            status=st, reason=reason, hint=hint_text, finish_reason=comp.finish_reason
        )
        row: Json = {
            "unit_id": require_str(unit, "unit_id", non_empty=True),
            "phase": "hint",
            "model_id": model_id,
            "problem_id": problem_id,
            "level": level,
            "prompt_version": prompt_ver,
            "hint_status": st,
            "reason": reason,
            "hint": hint_text,
            "has_code_block": contains_code_block(hint_text),
            "raw_text": comp.text,
            "reasoning": parsed.reasoning,
            "finish_reason": comp.finish_reason,
            "prompt_tokens": 0,
            "completion_tokens": comp.tokens,
            "tokens": comp.tokens,
            "seconds": comp.seconds,
            "peak_vram_mib": comp.peak_vram_mib,
        }
        hint_path = _hint_path(directory, model_id, problem_id, level)
        _ensure_dir(self.services.storage, hint_path.parent)
        _write_text_once(
            self.services.storage, hint_path, json.dumps(row, ensure_ascii=False, indent=2)
        )
        return row

    def _run_student_unit(self, unit: Json, config: M2PilotConfig, directory: Path) -> Json:
        self._ensure_hints_loaded(config, directory)
        model_id = require_str(unit, "model_id", non_empty=True)
        problem_id = require_str(unit, "problem_id", non_empty=True)
        condition = require_str(unit, "condition", non_empty=True)
        sample_idx = require_int(unit, "sample_index")
        entry = self._models_by_key[("student", model_id)]
        prompt_ver = entry.prompt_version or config.prompt_version
        templates = self._get_templates(prompt_ver)
        prob = self._problems_by_id[problem_id]
        ctx = ConditionContext(
            problem=prob,
            hints_by_key=self._hints_by_key,
            other_problem_pairing=self._other_pairing,
            other_problem_hint_source=config.other_problem_hint_source or "",
            other_problem_hint_level=config.other_problem_hint_level or 0,
        )
        prepared = self.condition_registry.get(condition).prepare(ctx)
        prompt_text, msgs = _render_pair(
            self.role_registry,
            entry.system_role_mode,
            templates.student_system,
            templates.student_user,
            build_student_variables(prob, prepared),
        )
        seed = require_int(entry.generation, "seed", context=model_id) + sample_idx
        comp: Completion = self._acquire_server(model_id).generate(
            prompt_text, _build_generation(entry, seed, msgs)
        )
        parsed = self.parser_registry.get(entry.output_parser).parse(
            comp.text, api_reasoning=comp.reasoning
        )
        code = extract_student_code(parsed.content, prob.language) if parsed.valid else None
        verdict = self.judge.evaluate(prob, code, prob.language).verdict if code is not None else "INVALID"
        return {
            "unit_id": require_str(unit, "unit_id", non_empty=True),
            "phase": "student",
            "model_id": model_id,
            "problem_id": problem_id,
            "condition": condition,
            "sample_index": sample_idx,
            "seed": seed,
            "hint_available": prepared.available,
            "hint_status": prepared.hint_status,
            "parse_ok": code is not None,
            "verdict": verdict,
            "ac": verdict == "AC",
            "reasoning": parsed.reasoning,
            "finish_reason": comp.finish_reason,
            "prompt_tokens": 0,
            "completion_tokens": comp.tokens,
            "tokens": comp.tokens,
            "seconds": comp.seconds,
            "peak_vram_mib": comp.peak_vram_mib,
        }

    def run_unit(self, unit: Json, spec: ModuleRunSpec, directory: Path) -> Json:
        if self._config is None or not self._problems_by_id:
            raise RuntimeError("M2PilotExecutor.run_unit called before load_units")
        config = self._get_config(spec)
        phase = require_str(unit, "phase", non_empty=True)
        handlers = {
            "diagnose": self._run_diagnose_unit,
            "hint": self._run_hint_unit,
            "student": self._run_student_unit,
        }
        handler = handlers.get(phase)
        if handler is None:
            raise ValueError(f"Unknown MOD-M2-pilot unit phase: {phase!r}")
        return handler(unit, config, directory)

    def compute_metrics(
        self,
        rows: Sequence[Json],
        spec: ModuleRunSpec,
        directory: Path,
        tracker: Tracking,
        gpu_snapshot: GpuSnapshot | None = None,
    ) -> Metrics:
        _ = gpu_snapshot
        config = self._get_config(spec)
        mismatch_path = directory / "artifact" / "verdict_mismatch.json"
        if self.services.storage.exists(mismatch_path):
            mismatch_payload = self.services.storage.read_json(mismatch_path)
            mismatch_count = require_int(mismatch_payload, "count", context=str(mismatch_path))
        else:
            mismatch_count = len(self._verdict_mismatches)
        metrics = compute_m2_pilot_metrics(
            rows,
            baseline_condition=config.baseline_condition,
            condition_registry=self.condition_registry,
            gpu_snapshots=self._model_gpu_snapshots,
            verdict_mismatch_count=mismatch_count,
            storage=self.services.storage,
            directory=directory,
        )
        hint_rows = [r for r in rows if require_str(r, "phase", non_empty=True) == "hint"]
        if hint_rows and self._problems_by_id:
            export_manual_grading_files(
                hint_rows,
                self._problems_by_id,
                grading_seed=config.grading_seed,
                storage=self.services.storage,
                directory=directory,
            )
        tracker.metrics(metrics)
        return metrics


def _classify_hint_payload(
    payload: object,
) -> tuple[HintStatus, str, str]:
    from gx.modules.m2_pilot.parsers import HintPayload

    if not isinstance(payload, HintPayload):
        return "invalid_output", "invalid_output", ""
    if payload.status == "insufficient_evidence":
        return "insufficient_evidence", "refused", ""
    return "ok", "ok", str(payload.hint or "").strip()


def make_m2_pilot_spec(
    pool_executor_factory: PoolExecutorFactory | None = None,
    *,
    prompts_dir: Path | None = None,
    condition_registry: ConditionRegistry | None = None,
    output_parser_registry: OutputParserRegistry | None = None,
    system_role_registry: SystemRoleRegistry | None = None,
) -> ModuleSpec:
    """Create `ModuleSpec` binding MOD-M2-pilot into the shared framework."""
    from gx.composition import m2_pilot_executor, validate_m2_pilot_spec_from_composition

    def _build(
        spec: ModuleRunSpec, services: Services, serving_provider: ServingProvider | None
    ) -> ModuleExecutor:
        if pool_executor_factory is not None:
            return pool_executor_factory(spec, services, serving_provider)
        return m2_pilot_executor(
            spec,
            services,
            serving_provider,
            prompts_dir=prompts_dir,
            condition_registry=condition_registry,
            output_parser_registry=output_parser_registry,
            system_role_registry=system_role_registry,
        )

    def _validate(s: ModuleRunSpec, m: ModelRegistry | None) -> None:
        validate_m2_pilot_spec_from_composition(
            s,
            m,
            condition_registry=condition_registry,
            output_parser_registry=output_parser_registry,
            system_role_registry=system_role_registry,
        )

    return ModuleSpec(
        name="m2_pilot",
        owner="Hậu",
        benchmarks=("eval-hint-v1",),
        metrics=("m2_pilot_quality",),
        primary_metric="m2_pilot_quality",
        executor_factory=_build,
        requires_model=True,
        uses_model_pool=True,
        pool_executor_factory=_build,
        validate_spec=_validate,
    )


def register(
    registry: ModuleRegistry,
    pool_executor_factory: PoolExecutorFactory | None = None,
    *,
    prompts_dir: Path | None = None,
    condition_registry: ConditionRegistry | None = None,
    output_parser_registry: OutputParserRegistry | None = None,
    system_role_registry: SystemRoleRegistry | None = None,
) -> None:
    """Register `m2_pilot` module with the central `ModuleRegistry`."""
    registry.register_spec(
        make_m2_pilot_spec(
            pool_executor_factory=pool_executor_factory,
            prompts_dir=prompts_dir,
            condition_registry=condition_registry,
            output_parser_registry=output_parser_registry,
            system_role_registry=system_role_registry,
        )
    )
