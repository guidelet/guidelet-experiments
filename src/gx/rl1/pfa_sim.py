"""Stage 3 PFA simulation experiment: fit comparison models, enforce gates, run scenarios & rankings."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from gx.blackout import BlackoutGuard, JsonStateStore
from gx.config import (
    RL1,
    ExperimentConfig,
    LogisticStaticSimReproducibilityConfig,
    PfaModelReproducibilityConfig,
    PfaSimModelRefConfig,
    PfaSimScenarioConfig,
    RL1PfaSimConfig,
)
from gx.ports import Clock, Json, Metrics, ResumableState, Storage, Tracking
from gx.rl1.data import prepare
from gx.rl1.env import DynamicsRegistry, default_dynamics_registry
from gx.rl1.evaluation import (
    build_sensitivity_report,
    evaluate,
    has_strict_pair_reversal,
    objective_sensitivity,
)
from gx.rl1.experiment import (
    _bind_guard,
    _fit_learner,
    _load_tables,
    save_and_checkpoint,
)
from gx.rl1.learner_eval import NEGATIVE_FAILURE_SLOPE_NOTE
from gx.rl1.model import (
    LearnerModel,
    LearnerRegistry,
    default_learner_registry,
    infer_test_profiles,
    with_coefficients,
)
from gx.rl1.policies import PolicyRegistry
from gx.rl1.types import Profile
from gx.run import RunLifecycle, Services

logger = logging.getLogger(__name__)

L9_DISCLOSURE = (
    "L9: pfa-main dung gamma và b_d (dat rho = b_w = 0); "
    "pfa-full giu nguyen rho, b_w uoc luong tu GĐ2 (sensitivity). "
    + NEGATIVE_FAILURE_SLOPE_NOTE
)
L10_DISCLOSURE = (
    "L10: tac dong goi y (ac_logit, meaningful_rate) la gia dinh simulator tuong minh trong config, "
    "khong tac dong truc tiep vao s hay f; ket luan chon chinh sach chi hop le khi thu hang on dinh "
    "qua cac scale va giua pfa-main voi logistic-static (nguoc lai phai neu ro su phu thuoc)."
)


class PfaSimError(RuntimeError):
    """Domain error for Stage 3 PFA simulation inputs or checkpoint state."""


class PfaSimReproducibilityError(PfaSimError):
    """Raised when Stage 3 reproducibility gate (a) or (b) fails."""


@dataclass(frozen=True)
class _PreparedSimData:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    difficulties: list[float]
    source_label: str
    dataset_revision: str | None
    dataset_summary: Json


@dataclass(frozen=True)
class _SimRuntime:
    directory: Path
    storage: Storage
    tracker: Tracking
    git_sha: str
    clock: Clock
    guard: BlackoutGuard | None
    state_store: ResumableState
    policy_registry: PolicyRegistry
    learner_registry: LearnerRegistry
    dynamics_registry: DynamicsRegistry


def _checkpoint_signature(config: ExperimentConfig) -> Json:
    assert config.rl1 is not None and config.rl1.pfa_sim is not None
    raw = {
        "seed": config.seed,
        "dataset": config.dataset.model_dump(mode="json"),
        "rl1_sim_grid": {
            "seeds": config.rl1.seeds,
            "policies": [p.model_dump(mode="json") for p in config.rl1.policies],
            "objective_lambda": config.rl1.objective_lambda,
            "objective_lambdas": config.rl1.objective_lambdas,
            "heuristic_k": config.rl1.heuristic_k,
            "problems_per_episode": config.rl1.problems_per_episode,
            "max_meaningful_failures": config.rl1.max_meaningful_failures,
            "max_decisions_per_problem": config.rl1.max_decisions_per_problem,
            "hints": config.rl1.hints.model_dump(mode="json"),
        },
        "pfa_sim": config.rl1.pfa_sim.model_dump(mode="json"),
    }
    normalized = json.loads(json.dumps(raw))
    assert isinstance(normalized, dict)
    return normalized


def _load_or_init_state(state_store: ResumableState, config: ExperimentConfig) -> Json:
    expected_sig = _checkpoint_signature(config)
    existing = state_store.load_state()
    if "signature" in existing:
        if existing["signature"] != expected_sig:
            raise PfaSimError(
                "Existing pfa_sim_state.json signature does not match current config; "
                "refusing silent state reuse."
            )
        return existing
    return {
        **existing,
        "signature": expected_sig,
        "fitted_models": {},
        "scenarios": {},
    }


def _prepare_sim_data(
    config: ExperimentConfig,
    dataset_path: Path | None,
    tables: tuple[pd.DataFrame, pd.DataFrame] | None,
) -> _PreparedSimData:
    attempts, problems, source_label = _load_tables(config, dataset_path, tables)
    frame = prepare(attempts, problems)
    train = frame[frame.split == "train"].copy()
    val = frame[frame.split == "val"].copy()
    test = frame[frame.split == "test"].copy()
    difficulties = test[["problem_id", "difficulty"]].drop_duplicates().difficulty.tolist()
    dataset_revision = (
        config.dataset.revision if config.dataset.source == "hf" else config.dataset.source
    )
    dataset_summary: Json = {
        "train_rows": len(train),
        "train_users": int(train.user_id.nunique()),
        "val_rows": len(val),
        "val_users": int(val.user_id.nunique()),
        "test_rows": len(test),
        "test_users": int(test.user_id.nunique()),
        "difficulties_count": len(difficulties),
    }
    return _PreparedSimData(
        train=train,
        val=val,
        test=test,
        difficulties=[float(d) for d in difficulties],
        source_label=source_label,
        dataset_revision=dataset_revision,
        dataset_summary=dataset_summary,
    )


def _model_coeff_dict(model: LearnerModel) -> dict[str, float]:
    return {
        name: float(val) for name, val in zip(model.feature_names, model.coefficients, strict=True)
    }


def _serialize_fitted_model(model: LearnerModel, fit_seconds: float) -> Json:
    return {
        "learner": model.learner_name,
        "feature_names": list(model.feature_names),
        "coefficients": _model_coeff_dict(model),
        "ability_sd": float(model.ability_sd),
        "poisson_coefficients": [float(v) for v in model.poisson_coefficients],
        "difficulty_mean": float(model.difficulty_mean),
        "difficulty_sd": float(model.difficulty_sd),
        "train_rows": int(model.train_rows),
        "train_users": len(model.train_users),
        "fit_time_seconds": float(fit_seconds),
        "fit_diagnostics": model.fit_diagnostics,
    }


def _check_pfa_model_gate(model: LearnerModel, rule: PfaModelReproducibilityConfig) -> Json:
    actual = _model_coeff_dict(model)
    diffs: dict[str, float] = {}
    failures: list[str] = []
    for name, expected in rule.expected_coefficients.items():
        if name not in actual:
            failures.append(f"Missing coefficient {name!r} in fitted model {rule.model!r}")
            continue
        diff = abs(actual[name] - float(expected))
        diffs[name] = diff
        if diff > rule.coefficient_tolerance:
            failures.append(
                f"coefficient {name}={actual[name]:.8f} differs from expected "
                f"{expected:.8f} by {diff:.8e} > {rule.coefficient_tolerance:.8e}"
            )
    return {
        "passed": len(failures) == 0,
        "expected_run_id": rule.expected_run_id,
        "model_label": rule.model,
        "coefficient_tolerance": rule.coefficient_tolerance,
        "expected_coefficients": {k: float(v) for k, v in rule.expected_coefficients.items()},
        "actual_coefficients": actual,
        "coeff_diffs": diffs,
        "failure_reasons": failures,
    }


def _check_logistic_sim_gate(
    sensitivity_payload: Json,
    rule: LogisticStaticSimReproducibilityConfig,
) -> Json:
    scale_entry = sensitivity_payload["scales"][str(float(rule.scale))]
    lambda_key = str(float(rule.objective_lambda))
    obj_summary = scale_entry["objective_lambdas"][lambda_key]["summary"]
    actual_means: dict[str, float] = {}
    actual_sds: dict[str, float | None] = {}
    diffs: dict[str, float] = {}
    failures: list[str] = []
    for policy, expected in rule.expected_objectives.items():
        if policy not in obj_summary:
            failures.append(f"Missing policy {policy!r} in logistic-static simulation output")
            continue
        mean_val = float(obj_summary[policy]["objective"]["mean"])
        std_raw = obj_summary[policy]["objective"]["std"]
        std_val = float(std_raw) if std_raw is not None else None
        actual_means[policy] = mean_val
        actual_sds[policy] = std_val
        diff = abs(mean_val - float(expected))
        diffs[policy] = diff
        if diff > rule.mean_tolerance:
            failures.append(
                f"policy {policy} objective mean={mean_val:.8f} differs from expected "
                f"{expected:.8f} by {diff:.8e} > {rule.mean_tolerance:.8e}"
            )
    return {
        "passed": len(failures) == 0,
        "expected_run_id": rule.expected_run_id,
        "scenario": rule.scenario,
        "scale": float(rule.scale),
        "objective_lambda": float(rule.objective_lambda),
        "mean_tolerance": rule.mean_tolerance,
        "expected_objectives": {k: float(v) for k, v in rule.expected_objectives.items()},
        "expected_objective_sds": {k: float(v) for k, v in rule.expected_objective_sds.items()},
        "actual_objectives": actual_means,
        "actual_objective_sds": actual_sds,
        "objective_diffs": diffs,
        "failure_reasons": failures,
    }


def _write_sim_artifacts(
    runtime: _SimRuntime,
    payload: Json,
    report_text: str | None = None,
) -> Path:
    artifact = runtime.directory / "artifact"
    runtime.storage.mkdir(artifact)
    json_path = artifact / "pfa_sim.json"
    runtime.storage.write_json(json_path, payload)
    runtime.tracker.artifact(json_path)
    if report_text is not None:
        report_path = artifact / "REPORT.md"
        runtime.storage.write_text(report_path, report_text)
        runtime.tracker.artifact(report_path)
    return artifact


def _fit_or_restore_single_model(
    spec: PfaSimModelRefConfig,
    train: pd.DataFrame,
    runtime: _SimRuntime,
    state: Json,
) -> tuple[LearnerModel, float]:
    cached: dict[str, Json] = state["fitted_models"]
    if spec.label in cached:
        entry = cached[spec.label]
        logger.info("Restored fitted model %r from checkpoint", spec.label)
        return LearnerModel(**entry["model"]), float(entry["fit_time_seconds"])
    if runtime.guard is not None:
        save_and_checkpoint(runtime.state_store, state, runtime.guard)
    started = runtime.clock.now()
    model = _fit_learner(
        train,
        spec.fit,
        runtime.directory,
        runtime.storage,
        runtime.tracker,
        learner=spec.learner,
        registry=runtime.learner_registry,
    )
    fit_seconds = float((runtime.clock.now() - started).total_seconds())
    state["fitted_models"][spec.label] = {"model": model.to_dict(), "fit_time_seconds": fit_seconds}
    save_and_checkpoint(runtime.state_store, state, runtime.guard)
    return model, fit_seconds


def _base_payload(
    status: str,
    config: ExperimentConfig,
    prepared: _PreparedSimData,
    fitted_models: dict[str, tuple[LearnerModel, float]],
    gates: Json,
    git_sha: str,
) -> Json:
    return {
        "status": status,
        "git_sha": git_sha,
        "dataset_repo": config.dataset.repo,
        "dataset_revision": prepared.dataset_revision,
        "source": prepared.source_label,
        "seed": config.seed,
        "resolved_config": config.model_dump(),
        "dataset_summary": prepared.dataset_summary,
        "fitted_models": {
            lbl: _serialize_fitted_model(model, secs) for lbl, (model, secs) in fitted_models.items()
        },
        "reproducibility_gates": gates,
        "notes": {"l9": L9_DISCLOSURE, "l10": L10_DISCLOSURE},
    }


def _fit_models_and_check_gate_a(
    sim_cfg: RL1PfaSimConfig,
    config: ExperimentConfig,
    prepared: _PreparedSimData,
    runtime: _SimRuntime,
    state: Json,
) -> tuple[dict[str, tuple[LearnerModel, float]], Json]:
    fitted_models: dict[str, tuple[LearnerModel, float]] = {}
    for spec in sim_cfg.models:
        model, fit_seconds = _fit_or_restore_single_model(spec, prepared.train, runtime, state)
        fitted_models[spec.label] = (model, fit_seconds)
        logger.info("Fitted %s (%s) in %.2fs", spec.label, spec.learner, fit_seconds)
    gates: Json = {}
    if sim_cfg.reproducibility is not None:
        gate_a = _check_pfa_model_gate(
            fitted_models[sim_cfg.reproducibility.pfa_model.model][0],
            sim_cfg.reproducibility.pfa_model,
        )
        gates["pfa_model"] = gate_a
        if not gate_a["passed"]:
            failed = _base_payload(
                "FAILED", config, prepared, fitted_models, gates, runtime.git_sha
            )
            _write_sim_artifacts(runtime, failed)
            raise PfaSimReproducibilityError(
                "PFA model reproducibility gate (a) failed: "
                + "; ".join(gate_a["failure_reasons"])
            )
    return fitted_models, gates


def _summarize_profiles(profiles: list[Profile]) -> Json:
    abilities = [float(p["ability"]) for p in profiles]
    efforts = [float(p["effort"]) for p in profiles]
    summary: Json = {
        "n_personas": len(profiles),
        "ability_mean": float(np.mean(abilities)),
        "ability_sd": float(np.std(abilities, ddof=1)) if len(abilities) > 1 else 0.0,
        "effort_mean": float(np.mean(efforts)),
        "effort_sd": float(np.std(efforts, ddof=1)) if len(efforts) > 1 else 0.0,
    }
    if profiles and "initial_cross_successes" in profiles[0]:
        s_vals = [int(p.get("initial_cross_successes", 0)) for p in profiles]
        f_vals = [int(p.get("initial_cross_failures", 0)) for p in profiles]
        summary["initial_s_mean"] = float(np.mean(s_vals))
        summary["initial_s_max"] = int(max(s_vals))
        summary["initial_f_cross_mean"] = float(np.mean(f_vals))
        summary["initial_f_cross_max"] = int(max(f_vals))
    return summary


def _evaluate_scenario_scales(
    spec: PfaSimScenarioConfig,
    scenario_model: LearnerModel,
    profiles: list[Profile],
    rl1_cfg: RL1,
    prepared: _PreparedSimData,
    runtime: _SimRuntime,
    state: Json,
) -> dict[float, Json]:
    dynamics = runtime.dynamics_registry.get(spec.dynamics)
    dynamics.validate_model(scenario_model)
    scales_cache: dict[str, Json] = state["scenarios"].setdefault(spec.label, {"scales": {}})["scales"]
    evals_by_scale: dict[float, Json] = {}
    for scale in rl1_cfg.hints.sensitivity_scales:
        scale_key = str(float(scale))
        if scale_key in scales_cache:
            evals_by_scale[float(scale)] = scales_cache[scale_key]
            logger.info("Restored scenario %r scale=%s from checkpoint", spec.label, scale_key)
            continue
        eval_res = evaluate(
            scenario_model,
            profiles,
            prepared.difficulties,
            rl1_cfg,
            runtime.policy_registry,
            scale=scale,
            dynamics=dynamics,
            dynamics_registry=runtime.dynamics_registry,
            include_problem_order=True,
        )
        scales_cache[scale_key] = eval_res
        save_and_checkpoint(runtime.state_store, state, runtime.guard)
        evals_by_scale[float(scale)] = eval_res
    return evals_by_scale


def _run_scenario(
    spec: PfaSimScenarioConfig,
    base_model: LearnerModel,
    config: ExperimentConfig,
    prepared: _PreparedSimData,
    runtime: _SimRuntime,
    state: Json,
    main_scale: float,
) -> Json:
    assert config.rl1 is not None
    rl1_cfg: RL1 = config.rl1
    scenario_model = with_coefficients(base_model, spec.coefficient_overrides)
    profiles = infer_test_profiles(
        scenario_model, prepared.test, registry=runtime.learner_registry
    )
    evals_by_scale = _evaluate_scenario_scales(
        spec, scenario_model, profiles, rl1_cfg, prepared, runtime, state
    )
    main_eval = evals_by_scale[main_scale]
    return {
        "role": spec.role,
        "model": spec.model,
        "dynamics": spec.dynamics,
        "coefficient_overrides": {k: float(v) for k, v in spec.coefficient_overrides.items()},
        "coefficients": _model_coeff_dict(scenario_model),
        "n_personas": len(profiles),
        "persona_summary": _summarize_profiles(profiles),
        "main_scale": main_scale,
        "main_evaluation": main_eval,
        "objective_sensitivity_at_main_scale": objective_sensitivity(
            main_eval, rl1_cfg.objective_lambdas
        ),
        "sensitivity": build_sensitivity_report(evals_by_scale, rl1_cfg),
        "ac_by_problem_order": {
            "main_scale": main_scale,
            "summary": main_eval["by_problem_order"]["summary"],
            "by_scale": {
                str(float(sc)): res["by_problem_order"]["summary"]
                for sc, res in evals_by_scale.items()
            },
        },
    }


def _ranking_order_str(groups: list[list[str]]) -> str:
    return " > ".join(" = ".join(group) for group in groups)


def _scenario_objective_entry(
    scale_entry: Json, lambda_key: str, policy_names: list[str]
) -> Json:
    obj_summary = scale_entry["objective_lambdas"][lambda_key]["summary"]
    groups = scale_entry["objective_lambdas"][lambda_key]["ranking_groups"]
    return {
        "order": _ranking_order_str(groups),
        "groups": groups,
        "means": {p: float(obj_summary[p]["objective"]["mean"]) for p in policy_names},
        "stds": {
            p: float(obj_summary[p]["objective"]["std"])
            if obj_summary[p]["objective"]["std"] is not None
            else None
            for p in policy_names
        },
    }


def _analyze_rankings(
    scenarios_out: dict[str, Json],
    sim_cfg: RL1PfaSimConfig,
    rl1_cfg: RL1,
    main_scale: float,
) -> Json:
    names = [p.name for p in rl1_cfg.policies]
    main_lambda = str(float(rl1_cfg.objective_lambda))
    per_scenario: Json = {}
    changed_across_scales: dict[str, bool] = {}
    reversal_across_scales: dict[str, bool] = {}
    for label, entry in scenarios_out.items():
        scale_map = entry["sensitivity"]["scales"]
        by_scale: Json = {
            sc_key: _scenario_objective_entry(sc_val, main_lambda, names)
            for sc_key, sc_val in scale_map.items()
        }
        groups_list = [v["groups"] for v in by_scale.values()]
        summaries = [
            sc_val["objective_lambdas"][main_lambda]["summary"] for sc_val in scale_map.values()
        ]
        per_scenario[label] = by_scale
        changed_across_scales[label] = any(g != groups_list[0] for g in groups_list[1:])
        reversal_across_scales[label] = has_strict_pair_reversal(summaries, names, "objective")
    ctrl_lbl, prim_lbl = sim_cfg.control_scenario, sim_cfg.primary_scenario
    by_scale_cmp: Json = {}
    for sc_key in per_scenario[prim_lbl]:
        p_grp = per_scenario[prim_lbl][sc_key]["groups"]
        c_grp = per_scenario[ctrl_lbl][sc_key]["groups"]
        by_scale_cmp[sc_key] = {
            "differs": p_grp != c_grp,
            prim_lbl: per_scenario[prim_lbl][sc_key]["order"],
            ctrl_lbl: per_scenario[ctrl_lbl][sc_key]["order"],
        }
    main_key = str(float(main_scale))
    any_diff = any(bool(v["differs"]) for v in by_scale_cmp.values())
    stable_note = (
        f"Thu hang objective giua {prim_lbl} va {ctrl_lbl} GIONG NHAU o moi scale, "
        if not any_diff
        else f"Thu hang objective giua {prim_lbl} va {ctrl_lbl} CO KHAC BIET theo scale; "
    )
    if any(changed_across_scales.values()):
        stable_note += "Thu hang THAY DOI giua cac effect scale -> ket luan chon chinh sach phu thuoc gia dinh simulator (L10)."
    else:
        stable_note += "Thu hang ON DINH qua cac effect scale trong cung kich ban (L10)."
    return {
        "objective_lambda": float(rl1_cfg.objective_lambda),
        "main_scale": float(main_scale),
        "per_scenario_objective_rankings": per_scenario,
        "objective_ranking_changed_across_scales": changed_across_scales,
        "objective_strict_pair_reversal_across_scales": reversal_across_scales,
        "pfa_main_vs_logistic_static": {
            "by_scale": by_scale_cmp,
            "at_main_scale": bool(by_scale_cmp[main_key]["differs"]),
            "any_scale_differs": any_diff,
        },
        "l10_conclusion_note": stable_note,
    }


def _pct_cell(value: Json) -> str:
    if value["mean"] is None:
        return "N/A"
    mean_pct = 100.0 * float(value["mean"])
    if value["std"] is None:
        return f"{mean_pct:.3f} ± N/A"
    return f"{mean_pct:.3f} ± {100.0 * float(value['std']):.3f}"


def _fmt_cell5(value: Json) -> str:
    if value["mean"] is None:
        return "N/A"
    mean_v = float(value["mean"])
    return f"{mean_v:.5f} ± {float(value['std']):.5f}" if value["std"] is not None else f"{mean_v:.5f} ± N/A"


def _append_scenario_markdown(lines: list[str], label: str, entry: Json, policies: list[str]) -> None:
    lines.extend(
        [
            f"### Kịch bản `{label}` (`dynamics={entry['dynamics']}`, `model={entry['model']}`)",
            "",
            f"- Hệ số: `{json.dumps(entry['coefficients'])}`",
            f"- Personas (`test`): `{entry['n_personas']}` (`summary`: `{json.dumps(entry['persona_summary'])}`)",
            "",
            f"#### Kết quả chính (`scale={entry['main_scale']}`, `λ={entry['main_evaluation']['objective_lambda']}`)",
            "",
            "| Policy | AC (%) | Dropout (%) | Mean hint / decision | Meaningful failures trước AC (solved) | Objective |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    summary = entry["main_evaluation"]["summary"]
    for p in policies:
        row = summary[p]
        lines.append(
            f"| {p} | {_pct_cell(row['ac_rate'])} | {_pct_cell(row['dropout_rate'])} | "
            f"{_fmt_cell5(row['mean_hint'])} | {_fmt_cell5(row['meaningful_to_ac'])} | {_fmt_cell5(row['objective'])} |"
        )
    lines.extend(["", "#### Sensitivity λ (`scale=1`)", "", "| λ | Thứ tự mean objective |", "|---:|---|"])
    for lam, res in entry["objective_sensitivity_at_main_scale"].items():
        lines.append(f"| {lam} | {_ranking_order_str(res['ranking_groups'])} |")
    lines.extend(
        [
            "",
            "#### Sensitivity effect scale (mặc định `λ=0.1`)",
            "",
            "| Scale | NONE objective | random objective | heuristic objective | WHAT objective | Thứ tự mean objective |",
            "|---:|---:|---:|---:|---:|---|",
        ]
    )
    lam_key = str(float(entry["main_evaluation"]["objective_lambda"]))
    for sc_key, sc_val in entry["sensitivity"]["scales"].items():
        obj_info = sc_val["objective_lambdas"][lam_key]
        s_map = obj_info["summary"]
        vals = " | ".join(_fmt_cell5(s_map[p]["objective"]) for p in policies)
        lines.append(f"| {sc_key} | {vals} | {_ranking_order_str(obj_info['ranking_groups'])} |")
    lines.extend(
        [
            "",
            f"#### Chi tiết 12 dòng `policy × seed` (`scale={entry['main_scale']}`, `λ={entry['main_evaluation']['objective_lambda']}`)",
            "",
            "| Policy | Seed | AC rate | Dropout | Mean hint | Meaningful-to-AC (solved) | Objective |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in entry["main_evaluation"]["per_seed"]:
        m2ac = f"{float(row['meaningful_to_ac']):.8f}" if row["meaningful_to_ac"] is not None else "N/A"
        lines.append(
            f"| {row['policy']} | {row['seed']} | {float(row['ac_rate']):.8f} | "
            f"{float(row['dropout_rate']):.8f} | {float(row['mean_hint']):.8f} | {m2ac} | {float(row['objective']):.8f} |"
        )
    lines.append("")


def _build_markdown_report(payload: Json, rl1_cfg: RL1) -> str:
    policies = [p.name for p in rl1_cfg.policies]
    gates = payload["reproducibility_gates"]
    lines = [
        "# RL-1 GĐ3 — Mô phỏng PFA mở rộng (`rl1-pfa-sim`)",
        "",
        f"- Nguồn dữ liệu: `{payload['source']}` (seed `{payload['seed']}`), git `{payload['git_sha']}`.",
        f"- {L9_DISCLOSURE}",
        f"- {L10_DISCLOSURE}",
        "",
        "## 1. Cổng tái lập",
        "",
        "```json",
        json.dumps(gates, indent=2),
        "```",
        "",
        "## 2. Kết quả từng kịch bản",
        "",
    ]
    for label, entry in payload["scenarios"].items():
        _append_scenario_markdown(lines, label, entry, policies)
    ra = payload["ranking_analysis"]
    lines.extend(
        [
            "## 3. Thứ hạng objective và cờ đổi hạng",
            "",
            f"- Đổi hạng giữa các scale (`λ={ra['objective_lambda']}`): `{json.dumps(ra['objective_ranking_changed_across_scales'])}`",
            f"- Đảo chiều cặp strict giữa các scale: `{json.dumps(ra['objective_strict_pair_reversal_across_scales'])}`",
            f"- So `{payload['resolved_config']['rl1']['pfa_sim']['primary_scenario']}` vs `{payload['resolved_config']['rl1']['pfa_sim']['control_scenario']}`: `{json.dumps(ra['pfa_main_vs_logistic_static'])}`",
            f"- Kết luận L10: {ra['l10_conclusion_note']}",
            "",
            "| Kịch bản | Scale | Thứ tự mean objective |",
            "|---|---:|---|",
        ]
    )
    for lbl, by_sc in ra["per_scenario_objective_rankings"].items():
        for sc_key, info in by_sc.items():
            lines.append(f"| {lbl} | {sc_key} | {info['order']} |")
    lines.extend(["", "## 4. Động lực theo thứ tự đề trong episode (AC%, `scale=1`)", ""])
    orders = [str(i) for i in range(1, rl1_cfg.problems_per_episode + 1)]
    header = "| Kịch bản | Policy | " + " | ".join(f"Đề {o}" for o in orders) + " | Δ(Đề cuối − Đề 1) điểm % |"
    sep = "|---|---|" + "---:|" * (len(orders) + 1)
    lines.extend([header, sep])
    for lbl, entry in payload["scenarios"].items():
        by_order = entry["ac_by_problem_order"]["summary"]
        for p in policies:
            p_map = by_order[p]["problem_orders"]
            cells = " | ".join(_pct_cell(p_map[o]) for o in orders)
            delta = _pct_cell(by_order[p]["delta_last_minus_first"])
            lines.append(f"| {lbl} | {p} | {cells} | {delta} |")
    lines.append("")
    return "\n".join(lines)


def _collect_sim_metrics(payload: Json, rl1_cfg: RL1) -> Metrics:
    metrics: Metrics = {}
    gates = payload["reproducibility_gates"]
    if "pfa_model" in gates:
        metrics["gate.pfa_model.passed"] = 1.0 if gates["pfa_model"]["passed"] else 0.0
    if "logistic_static_sim" in gates:
        metrics["gate.logistic_static_sim.passed"] = (
            1.0 if gates["logistic_static_sim"]["passed"] else 0.0
        )
    ra = payload["ranking_analysis"]
    metrics["ranking.pfa_main_vs_logistic_static.at_main_scale"] = (
        1.0 if ra["pfa_main_vs_logistic_static"]["at_main_scale"] else 0.0
    )
    metrics["ranking.pfa_main_vs_logistic_static.any_scale_differs"] = (
        1.0 if ra["pfa_main_vs_logistic_static"]["any_scale_differs"] else 0.0
    )
    last_order = str(rl1_cfg.problems_per_episode)
    for lbl, entry in payload["scenarios"].items():
        metrics[f"{lbl}.ranking_changed_across_scales"] = (
            1.0 if ra["objective_ranking_changed_across_scales"][lbl] else 0.0
        )
        for p, row in entry["main_evaluation"]["summary"].items():
            metrics[f"{lbl}.{p}.ac_rate.mean"] = float(row["ac_rate"]["mean"])
            metrics[f"{lbl}.{p}.objective.mean"] = float(row["objective"]["mean"])
            if row["objective"]["std"] is not None:
                metrics[f"{lbl}.{p}.objective.std"] = float(row["objective"]["std"])
        none_orders = entry["ac_by_problem_order"]["summary"]["NONE"]
        metrics[f"{lbl}.NONE.order_1.ac_rate.mean"] = float(none_orders["problem_orders"]["1"]["mean"])
        metrics[f"{lbl}.NONE.order_{last_order}.ac_rate.mean"] = float(
            none_orders["problem_orders"][last_order]["mean"]
        )
        metrics[f"{lbl}.NONE.order_delta.ac_rate.mean"] = float(
            none_orders["delta_last_minus_first"]["mean"]
        )
    return metrics


def _resolve_main_scale(rl1_cfg: RL1, sim_cfg: RL1PfaSimConfig) -> float:
    if sim_cfg.reproducibility is not None:
        return float(sim_cfg.reproducibility.logistic_static_sim.scale)
    scales = [float(s) for s in rl1_cfg.hints.sensitivity_scales]
    return 1.0 if 1.0 in scales else scales[0]


def _execute_scenarios_with_gate_b(
    sim_cfg: RL1PfaSimConfig,
    config: ExperimentConfig,
    prepared: _PreparedSimData,
    runtime: _SimRuntime,
    state: Json,
    fitted_models: dict[str, tuple[LearnerModel, float]],
    gates: Json,
    main_scale: float,
) -> dict[str, Json]:
    scenario_specs = {s.label: s for s in sim_cfg.scenarios}
    run_order = [sim_cfg.control_scenario, sim_cfg.primary_scenario, *sim_cfg.sensitivity_scenarios]
    scenarios_out: dict[str, Json] = {}
    for label in run_order:
        spec = scenario_specs[label]
        scenarios_out[label] = _run_scenario(
            spec, fitted_models[spec.model][0], config, prepared, runtime, state, main_scale
        )
        if (
            sim_cfg.reproducibility is not None
            and label == sim_cfg.reproducibility.logistic_static_sim.scenario
        ):
            gate_b = _check_logistic_sim_gate(
                scenarios_out[label]["sensitivity"],
                sim_cfg.reproducibility.logistic_static_sim,
            )
            gates["logistic_static_sim"] = gate_b
            if not gate_b["passed"]:
                failed = _base_payload(
                    "FAILED", config, prepared, fitted_models, gates, runtime.git_sha
                )
                failed["scenarios"] = scenarios_out
                _write_sim_artifacts(runtime, failed)
                raise PfaSimReproducibilityError(
                    "Logistic-static simulation reproducibility gate (b) failed: "
                    + "; ".join(gate_b["failure_reasons"])
                )
    return scenarios_out


def run_pfa_sim_experiment(
    config: ExperimentConfig,
    dataset_path: Path | None,
    directory: Path,
    tracker: Tracking,
    storage: Storage,
    git_sha: str,
    policy_registry: PolicyRegistry,
    *,
    clock: Clock,
    guard: BlackoutGuard | None = None,
    state_store: ResumableState | None = None,
    learner_registry: LearnerRegistry | None = None,
    dynamics_registry: DynamicsRegistry | None = None,
    tables: tuple[pd.DataFrame, pd.DataFrame] | None = None,
) -> tuple[Metrics, Path]:
    """Run Stage 3 PFA simulation scenarios with reproducibility gates and blackout checkpointing."""
    assert config.rl1 is not None and config.rl1.pfa_sim is not None
    rl1_cfg, sim_cfg = config.rl1, config.rl1.pfa_sim
    runtime = _SimRuntime(
        directory=directory,
        storage=storage,
        tracker=tracker,
        git_sha=git_sha,
        clock=clock,
        guard=guard,
        state_store=state_store or JsonStateStore(directory / "pfa_sim_state.json"),
        policy_registry=policy_registry,
        learner_registry=learner_registry or default_learner_registry(),
        dynamics_registry=dynamics_registry or default_dynamics_registry(),
    )
    prepared = _prepare_sim_data(config, dataset_path, tables)
    state = _load_or_init_state(runtime.state_store, config)
    fitted_models, gates = _fit_models_and_check_gate_a(sim_cfg, config, prepared, runtime, state)
    main_scale = _resolve_main_scale(rl1_cfg, sim_cfg)
    scenarios_out = _execute_scenarios_with_gate_b(
        sim_cfg, config, prepared, runtime, state, fitted_models, gates, main_scale
    )
    payload = _base_payload("FINISHED", config, prepared, fitted_models, gates, runtime.git_sha)
    payload["scenarios"] = scenarios_out
    payload["ranking_analysis"] = _analyze_rankings(scenarios_out, sim_cfg, rl1_cfg, main_scale)
    report_text = _build_markdown_report(payload, rl1_cfg)
    artifact = _write_sim_artifacts(runtime, payload, report_text)
    return _collect_sim_metrics(payload, rl1_cfg), artifact


class RL1PfaSimRun(RunLifecycle):
    """RunLifecycle executor for kind='rl1-pfa-sim'."""

    def __init__(
        self,
        services: Services,
        policy_registry: PolicyRegistry,
        guard: BlackoutGuard | None = None,
        learner_registry: LearnerRegistry | None = None,
        dynamics_registry: DynamicsRegistry | None = None,
    ) -> None:
        super().__init__(services)
        self.policy_registry = policy_registry
        self.guard = guard
        self.learner_registry = learner_registry
        self.dynamics_registry = dynamics_registry

    def work(
        self, config: ExperimentConfig, dataset: Path | None, directory: Path, tracker: Tracking
    ) -> tuple[Metrics, Path]:
        assert config.rl1 is not None
        self.services.store.tag(tracker.run_id, "run_kind", config.kind)
        _bind_guard(self.guard, self.services.store, tracker.run_id)
        git_sha = str(self.services.runtime.git_state(self.services.root)["commit"])
        return run_pfa_sim_experiment(
            config,
            dataset,
            directory,
            tracker,
            self.services.storage,
            git_sha,
            self.policy_registry,
            clock=self.services.clock,
            guard=self.guard,
            learner_registry=self.learner_registry,
            dynamics_registry=self.dynamics_registry,
        )

