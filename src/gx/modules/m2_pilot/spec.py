"""Configuration validation and workload calculation for MOD-M2-pilot."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from gx.framework.models import ModelRegistry
from gx.framework.runner import REQUIRED_SERVING_KEYS, ModuleModelSpec, ModuleRunSpec
from gx.gpu import GpuBudget
from gx.modules.m2_pilot.conditions import ConditionRegistry, default_condition_registry
from gx.modules.m2_pilot.parsers import (
    OutputParserRegistry,
    SystemRoleRegistry,
    default_output_parser_registry,
    default_system_role_registry,
)
from gx.modules.m2_pilot.sampling import SplitName

REQUIRED_GENERATION_KEYS: tuple[str, ...] = (
    "temperature",
    "top_p",
    "top_k",
    "repetition_penalty",
    "max_tokens",
    "seed",
)
_HEX_40 = re.compile(r"^[0-9a-f]{40}$")
_UNDECIDED_TOKENS: frozenset[str] = frozenset(
    {"tbd", "todo", "q1", "q2", "q3", "q4", "<tbd>", "<chưa chốt>"}
)


@dataclass(frozen=True)
class PilotModelEntry:
    """Validated per-model runtime, serving, generation, and parsing configuration."""

    model_id: str
    role: Literal["hint", "student"]
    gpu: GpuBudget
    serving: dict[str, int | float | str | bool | None]
    generation: dict[str, int | float | str | bool | None]
    chat_template_kwargs: dict[str, bool | str | int | float] | None
    output_parser: str
    system_role_mode: str
    prompt_version: str | None


@dataclass(frozen=True)
class M2PilotConfig:
    """Fully validated configuration extracted from a `ModuleRunSpec`."""

    dataset_repo: str
    dataset_revision: str
    prompt_version: str
    split: SplitName
    sample_seed: int
    pair_seed: int
    grading_seed: int
    wa_sample_count: int
    max_problems: int | None
    k: int
    levels: tuple[int, ...]
    other_problem_hint_source: str | None
    other_problem_hint_level: int | None
    conditions: tuple[str, ...]
    hint_models: tuple[PilotModelEntry, ...]
    student_models: tuple[PilotModelEntry, ...]


def _is_undecided(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        stripped = value.strip().lower()
        return stripped == "" or stripped in _UNDECIDED_TOKENS
    return False


def _require_int_param(params: Mapping[str, object], key: str, minimum: int = 0) -> int:
    val = params.get(key)
    if isinstance(val, bool) or not isinstance(val, int) or val < minimum:
        raise ValueError(f"Parameter {key!r} must be an integer >= {minimum}, got {val!r}")
    return val


def _parse_split(params: Mapping[str, object]) -> SplitName:
    raw = params.get("split")
    if raw == "pilot":
        return "pilot"
    if raw == "tune":
        return "tune"
    raise ValueError(f"Parameter 'split' must be 'pilot' or 'tune', got {raw!r}")


def _parse_levels(params: Mapping[str, object]) -> tuple[int, ...]:
    raw = params.get("levels")
    if not isinstance(raw, list) or not raw:
        raise ValueError("Parameter 'levels' must be a non-empty list of integers in 1..4")
    levels: list[int] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int) or item not in {1, 2, 3, 4}:
            raise ValueError(f"Invalid level {item!r} in 'levels'; expected ints in {{1, 2, 3, 4}}")
        if item in levels:
            raise ValueError(f"Duplicate level L{item} in 'levels'")
        levels.append(item)
    return tuple(levels)


def _validate_generation(model_id: str, generation: Mapping[str, int | float | str | bool | None]) -> None:
    if not generation:
        raise ValueError(f"Model {model_id!r} missing required 'generation' parameters (Q3)")
    for key in REQUIRED_GENERATION_KEYS:
        val = generation.get(key)
        if _is_undecided(val):
            raise ValueError(
                f"Model {model_id!r} has undecided/missing generation parameter {key!r}={val!r} (Q3)"
            )
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise TypeError(
                f"Model {model_id!r} generation parameter {key!r} must be numeric, got {val!r}"
            )
    max_tok = generation["max_tokens"]
    if isinstance(max_tok, float) or not isinstance(max_tok, int) or max_tok <= 0:
        raise TypeError(f"Model {model_id!r} max_tokens must be positive integer")
    if isinstance(generation["top_k"], float) or isinstance(generation["seed"], float):
        raise TypeError(f"Model {model_id!r} top_k and seed must be integers")


def _clean_chat_template_kwargs(
    model_id: str,
    raw: Mapping[str, int | float | str | bool | None] | None,
) -> dict[str, bool | str | int | float] | None:
    if raw is None:
        return None
    cleaned: dict[str, bool | str | int | float] = {}
    for k, v in raw.items():
        if v is None:
            raise TypeError(f"Model {model_id!r} chat_template_kwargs[{k!r}] must not be null")
        cleaned[k] = v
    return cleaned


def _validate_model_spec(
    item: ModuleModelSpec,
    model_registry: ModelRegistry | None,
    parser_reg: OutputParserRegistry,
    role_reg: SystemRoleRegistry,
) -> PilotModelEntry:
    if _is_undecided(item.model_id):
        raise ValueError(f"Undecided model_id {item.model_id!r} in YAML (Q1/Q2)")
    role_val: Literal["hint", "student"]
    if item.role == "hint":
        role_val = "hint"
    elif item.role == "student":
        role_val = "student"
    else:
        raise ValueError(f"Model {item.model_id!r} role must be 'hint' or 'student', got {item.role!r}")
    if model_registry is not None:
        if item.model_id not in model_registry:
            raise ValueError(f"Model {item.model_id!r} chưa đăng ký trong configs/models.yaml (Q1/Q2)")
        reg_entry = model_registry.get(item.model_id)
        if not _HEX_40.match(reg_entry.revision):
            raise ValueError(f"Model {item.model_id!r} revision must be 40-hex SHA (Q2)")
    if item.gpu is None:
        raise ValueError(f"Model {item.model_id!r} requires explicit 'gpu' budget")
    for key in REQUIRED_SERVING_KEYS:
        if _is_undecided(item.serving.get(key)):
            raise ValueError(f"Model {item.model_id!r} missing required serving key {key!r}")
    _validate_generation(item.model_id, item.generation)
    if not item.output_parser.strip():
        raise ValueError(f"Model {item.model_id!r} requires explicit 'output_parser'")
    parser_reg.get(item.output_parser)
    if not item.system_role_mode.strip():
        raise ValueError(f"Model {item.model_id!r} requires explicit 'system_role_mode'")
    role_reg.get(item.system_role_mode)
    return PilotModelEntry(
        model_id=item.model_id,
        role=role_val,
        gpu=item.gpu,
        serving=dict(item.serving),
        generation=dict(item.generation),
        chat_template_kwargs=_clean_chat_template_kwargs(item.model_id, item.chat_template_kwargs),
        output_parser=item.output_parser,
        system_role_mode=item.system_role_mode,
        prompt_version=item.prompt_version,
    )


def _validate_other_source(
    params: Mapping[str, object],
    hint_ids: set[str],
    levels: tuple[int, ...],
    required: bool,
) -> tuple[str | None, int | None]:
    raw_src = params.get("other_problem_hint_source")
    raw_lvl = params.get("other_problem_hint_level")
    if required:
        if not isinstance(raw_src, str) or _is_undecided(raw_src):
            raise ValueError("Missing required 'other_problem_hint_source' parameter")
        if raw_src not in hint_ids:
            raise ValueError(
                f"other_problem_hint_source {raw_src!r} must belong to hint models {sorted(hint_ids)}"
            )
        if isinstance(raw_lvl, bool) or not isinstance(raw_lvl, int) or raw_lvl not in levels:
            raise ValueError(
                f"other_problem_hint_level {raw_lvl!r} must belong to levels {levels}"
            )
        return raw_src, raw_lvl
    return (raw_src if isinstance(raw_src, str) else None), (
        raw_lvl if isinstance(raw_lvl, int) and not isinstance(raw_lvl, bool) else None
    )


def _validate_conditions(
    params: Mapping[str, object],
    hint_ids: list[str],
    levels: tuple[int, ...],
    is_smoke: bool,
    condition_registry: ConditionRegistry | None,
) -> tuple[str, ...]:
    raw_conds = params.get("conditions")
    if not isinstance(raw_conds, list) or not raw_conds or not all(isinstance(c, str) for c in raw_conds):
        raise ValueError("Parameter 'conditions' must be a non-empty list of strings")
    conds = tuple(str(c) for c in raw_conds)
    if len(set(conds)) != len(conds):
        raise ValueError("Duplicate entries in 'conditions'")
    cond_reg = condition_registry or default_condition_registry(hint_ids, levels)
    for cname in conds:
        cond_reg.get(cname)
    if not is_smoke and "no_hint" not in conds:
        raise ValueError("MOD-M2-pilot requires 'no_hint' in conditions for ac_gain")
    return conds


def parse_m2_pilot_config(
    spec: ModuleRunSpec,
    *,
    model_registry: ModelRegistry | None = None,
    condition_registry: ConditionRegistry | None = None,
    output_parser_registry: OutputParserRegistry | None = None,
    system_role_registry: SystemRoleRegistry | None = None,
) -> M2PilotConfig:
    """Parse and strictly validate MOD-M2-pilot YAML specification."""
    if spec.module != "m2_pilot":
        raise ValueError(f"Expected module 'm2_pilot', got {spec.module!r}")
    if _is_undecided(spec.prompt_version):
        raise ValueError("Missing required prompt_version (Q4)")
    parser_reg = output_parser_registry or default_output_parser_registry()
    role_reg = system_role_registry or default_system_role_registry()
    entries = [_validate_model_spec(m, model_registry, parser_reg, role_reg) for m in spec.models]
    hints = tuple(e for e in entries if e.role == "hint")
    students = tuple(e for e in entries if e.role == "student")
    is_smoke = spec.run_kind == "smoke"
    if not is_smoke and (not hints or not students):
        raise ValueError("MOD-M2-pilot requires at least one 'hint' model and one 'student' model")
    if not entries:
        raise ValueError("MOD-M2-pilot requires at least one model entry")
    params = spec.parameters
    levels = _parse_levels(params)
    split = _parse_split(params)
    conds = _validate_conditions(params, [e.model_id for e in hints], levels, is_smoke, condition_registry)
    other_req = (not is_smoke) or ("other_problem_hint" in conds)
    other_src, other_lvl = _validate_other_source(params, {e.model_id for e in hints}, levels, other_req)
    max_probs_raw = spec.max_problems if spec.max_problems is not None else params.get("max_problems")
    max_probs: int | None = None
    if max_probs_raw is not None:
        if isinstance(max_probs_raw, bool) or not isinstance(max_probs_raw, int) or max_probs_raw < 1:
            raise ValueError(f"Parameter 'max_problems' must be >= 1, got {max_probs_raw!r}")
        max_probs = max_probs_raw
    return M2PilotConfig(
        dataset_repo=spec.dataset_repo or "",
        dataset_revision=spec.dataset_revision or "",
        prompt_version=spec.prompt_version,
        split=split,
        sample_seed=_require_int_param(params, "sample_seed"),
        pair_seed=_require_int_param(params, "pair_seed"),
        grading_seed=_require_int_param(params, "grading_seed"),
        wa_sample_count=_require_int_param(params, "wa_sample_count"),
        max_problems=max_probs,
        k=_require_int_param(params, "k", minimum=1),
        levels=levels,
        other_problem_hint_source=other_src,
        other_problem_hint_level=other_lvl,
        conditions=conds,
        hint_models=hints,
        student_models=students,
    )


def validate_m2_pilot_spec(
    spec: ModuleRunSpec,
    *,
    model_registry: ModelRegistry | None = None,
    condition_registry: ConditionRegistry | None = None,
    output_parser_registry: OutputParserRegistry | None = None,
    system_role_registry: SystemRoleRegistry | None = None,
) -> M2PilotConfig:
    """Validate and return typed `M2PilotConfig` (alias for callers and tests)."""
    return parse_m2_pilot_config(
        spec,
        model_registry=model_registry,
        condition_registry=condition_registry,
        output_parser_registry=output_parser_registry,
        system_role_registry=system_role_registry,
    )


def compute_workload(
    *,
    n_problems: int,
    k: int,
    n_hint_models: int,
    n_levels: int,
    n_student_models: int,
    n_conditions: int,
) -> dict[str, int]:
    """Compute exact inference & judge unit counts across diagnosis, hints, and repairs."""
    diagnose_gens = n_problems * n_hint_models
    hint_gens = n_problems * n_hint_models * n_levels
    student_gens = n_problems * n_conditions * k * n_student_models
    return {
        "diagnose_generations": diagnose_gens,
        "hint_generations": hint_gens,
        "student_generations": student_gens,
        "judge_evaluations": student_gens,
        "total_units": diagnose_gens + hint_gens + student_gens,
    }
