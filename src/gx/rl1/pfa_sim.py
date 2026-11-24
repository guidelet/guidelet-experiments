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
    PfaModelReproducibilityConfig,
    PfaSimModelRefConfig,
    PfaSimScenarioConfig,
    PolicySpec,
    RL1PfaSimConfig,
    ScenarioSimReproducibilityConfig,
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
from gx.rl1.gd4_training import (
    append_gd4_ablation_markdown,
    compute_ablation_summary,
    merge_evaluations,
    train_and_evaluate_scenario_variants,
)
from gx.rl1.initial_state import InitialStateRegistry, default_initial_state_registry
from gx.rl1.learner_eval import NEGATIVE_FAILURE_SLOPE_NOTE
from gx.rl1.model import (
    LearnerModel,
    LearnerRegistry,
    PersonaInferenceResult,
    PersonaSourceRegistry,
    default_learner_registry,
    default_persona_source_registry,
    infer_test_profiles_with_summary,
    infer_training_profiles_with_summary,
    with_coefficients,
)
from gx.rl1.policies import PolicyRegistry
from gx.rl1.replay import ReplayRegistry
from gx.rl1.rewards import RewardRegistry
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
L11_DISCLOSURE = (
    "L11: kich ban nguoi hoc moi dat s = f_cross = 0 luc dau va uoc luong ability/effort tu de dau tien "
    "theo ts (cung 20 de/episode la gia dinh mo phong, khong uoc luong tu du lieu); "
    "so sanh dua tren SD 3 seed va khong tuyen bo y nghia thong ke."
)
L12_DISCLOSURE = (
    "L12: ability nguoi hoc moi ~ prior N(0, ability_sd_train^2) (clip theo ability_bounds, "
    "ghi n_ability_clipped) la gia dinh mo phong; effort giu nguyen nhu first_problem; "
    "co tran (AC o scale 1 >= 97% voi ca 4 chinh sach) chi de ghi han che, khong dung."
)
G1_DISCLOSURE = (
    "G1 (GD4): Q-learning dang bang (5 hanh dong, quan sat san co cua env, khong them dac trung) "
    "huan luyen tren tap persona suy tu split val (tach biet hoan toan voi test) va danh gia tren test; "
    "so sanh dua tren mean ± SD 3 seed, khong tuyen bo y nghia thong ke."
)
CEILING_AC_THRESHOLD = 0.97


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
    val_difficulties: list[float]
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
    initial_state_registry: InitialStateRegistry
    persona_source_registry: PersonaSourceRegistry
    reward_registry: RewardRegistry | None = None
    replay_registry: ReplayRegistry | None = None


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
    val_difficulties = val[["problem_id", "difficulty"]].drop_duplicates().difficulty.tolist()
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
        val_difficulties=[float(d) for d in val_difficulties],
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


def _check_sim_reproducibility_gate(
    sensitivity_payload: Json,
    rule: ScenarioSimReproducibilityConfig,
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
            failures.append(f"Missing policy {policy!r} in {rule.scenario!r} simulation output")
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


_check_logistic_sim_gate = _check_sim_reproducibility_gate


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
    notes: Json = {"l9": L9_DISCLOSURE, "l10": L10_DISCLOSURE}
    assert config.rl1 is not None and config.rl1.pfa_sim is not None
    if any(
        s.initial_state == "zero" or s.persona_source in {"first_problem", "prior_sample"}
        for s in config.rl1.pfa_sim.scenarios
    ):
        notes["l11"] = L11_DISCLOSURE
    if any(s.persona_source == "prior_sample" for s in config.rl1.pfa_sim.scenarios):
        notes["l12"] = L12_DISCLOSURE
    if config.rl1.pfa_sim.q_training is not None:
        notes["g1"] = G1_DISCLOSURE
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
        "notes": notes,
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


def _summarize_profiles(persona_res: PersonaInferenceResult) -> Json:
    profiles = persona_res.profiles
    abilities = [float(p["ability"]) for p in profiles]
    efforts = [float(p["effort"]) for p in profiles]
    summary: Json = {
        "n_personas": len(profiles),
        "n_candidate_users": persona_res.n_candidate_users,
        "n_excluded": persona_res.n_excluded_users,
        "n_ability_clipped": persona_res.n_ability_clipped,
        "ability_mean": float(np.mean(abilities)) if abilities else None,
        "ability_sd": float(np.std(abilities, ddof=1)) if len(abilities) > 1 else 0.0,
        "effort_mean": float(np.mean(efforts)) if efforts else None,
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
    init_strategy = runtime.initial_state_registry.get(spec.initial_state)
    init_strategy.validate_dynamics_name(dynamics.name)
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
            initial_state=init_strategy,
            initial_state_registry=runtime.initial_state_registry,
            include_problem_order=True,
        )
        scales_cache[scale_key] = eval_res
        save_and_checkpoint(runtime.state_store, state, runtime.guard)
        evals_by_scale[float(scale)] = eval_res
    return evals_by_scale


def _all_policy_names(rl1_cfg: RL1, sim_cfg: RL1PfaSimConfig) -> list[str]:
    names = [p.name for p in rl1_cfg.policies]
    if sim_cfg.q_training is not None:
        names.extend(v.name for v in sim_cfg.q_training.variants)
    return names


def _build_scenario_payload(
    spec: PfaSimScenarioConfig,
    scenario_model: LearnerModel,
    persona_res: PersonaInferenceResult,
    scenario_rl1: RL1,
    problems_per_episode: int,
    main_scale: float,
    fixed_evals_by_scale: dict[float, Json],
    evals_by_scale: dict[float, Json],
    all_policy_names: list[str],
    *,
    train_persona_res: PersonaInferenceResult | None = None,
    ablation: Json | None = None,
    learning_curves: Json | None = None,
    training_stats: Json | None = None,
) -> Json:
    fixed_main_eval = fixed_evals_by_scale[main_scale]
    fixed_ac_means = [float(row["ac_rate"]["mean"]) for row in fixed_main_eval["summary"].values()]
    min_policy_ac = min(fixed_ac_means) if fixed_ac_means else 0.0
    ceiling_flag = bool(fixed_ac_means and all(ac >= CEILING_AC_THRESHOLD for ac in fixed_ac_means))

    main_eval = evals_by_scale[main_scale]
    sensitivity_rl1 = (
        scenario_rl1
        if len(all_policy_names) == len(scenario_rl1.policies)
        else scenario_rl1.model_copy(
            update={"policies": [PolicySpec(name=name) for name in all_policy_names]}
        )
    )
    payload: Json = {
        "role": spec.role,
        "model": spec.model,
        "dynamics": spec.dynamics,
        "problems_per_episode": problems_per_episode,
        "initial_state": spec.initial_state,
        "persona_source": spec.persona_source,
        "persona_sample_seed": spec.persona_sample_seed,
        "train_persona_sample_seed": spec.train_persona_sample_seed,
        "coefficient_overrides": {k: float(v) for k, v in spec.coefficient_overrides.items()},
        "coefficients": _model_coeff_dict(scenario_model),
        "n_personas": len(persona_res.profiles),
        "n_excluded_personas": persona_res.n_excluded_users,
        "n_ability_clipped": persona_res.n_ability_clipped,
        "persona_summary": _summarize_profiles(persona_res),
        "main_scale": main_scale,
        "ceiling_flag": ceiling_flag,
        "ceiling_ac_threshold": CEILING_AC_THRESHOLD,
        "min_policy_ac_at_main_scale": min_policy_ac,
        "main_evaluation": main_eval,
        "objective_sensitivity_at_main_scale": objective_sensitivity(
            main_eval, scenario_rl1.objective_lambdas
        ),
        "sensitivity": build_sensitivity_report(evals_by_scale, sensitivity_rl1),
        "ac_by_problem_order": {
            "problems_per_episode": problems_per_episode,
            "main_scale": main_scale,
            "summary": main_eval["by_problem_order"]["summary"],
            "by_scale": {
                str(float(sc)): res["by_problem_order"]["summary"]
                for sc, res in evals_by_scale.items()
            },
        },
    }
    if train_persona_res is not None:
        all_ac_means = [float(row["ac_rate"]["mean"]) for row in main_eval["summary"].values()]
        payload["ceiling_flag_all_policies"] = bool(
            all_ac_means and all(ac >= CEILING_AC_THRESHOLD for ac in all_ac_means)
        )
        payload["train_persona_summary"] = _summarize_profiles(train_persona_res)
    if ablation is not None:
        payload["ablation"] = ablation
    if learning_curves is not None:
        payload["learning_curves"] = learning_curves
    if training_stats is not None:
        payload["training_stats"] = training_stats
    return payload


def _run_scenario(
    spec: PfaSimScenarioConfig,
    base_model: LearnerModel,
    config: ExperimentConfig,
    prepared: _PreparedSimData,
    runtime: _SimRuntime,
    state: Json,
    main_scale: float,
    *,
    gate_checks: list[tuple[str, str, ScenarioSimReproducibilityConfig]] | None = None,
    scenarios_out: dict[str, Json] | None = None,
    fitted_models: dict[str, tuple[LearnerModel, float]] | None = None,
    gates: Json | None = None,
) -> Json:
    if config.rl1 is None or config.rl1.pfa_sim is None:
        raise PfaSimError("RL1 pfa_sim configuration is required")
    rl1_cfg, sim_cfg = config.rl1, config.rl1.pfa_sim
    problems_per_episode = (
        spec.problems_per_episode
        if spec.problems_per_episode is not None
        else rl1_cfg.problems_per_episode
    )
    scenario_rl1 = (
        rl1_cfg
        if problems_per_episode == rl1_cfg.problems_per_episode
        else rl1_cfg.model_copy(update={"problems_per_episode": problems_per_episode})
    )
    scenario_model = with_coefficients(base_model, spec.coefficient_overrides)
    persona_res = infer_test_profiles_with_summary(
        scenario_model,
        prepared.test,
        registry=runtime.learner_registry,
        persona_source=spec.persona_source,
        persona_source_registry=runtime.persona_source_registry,
        initial_state=spec.initial_state,
        initial_state_registry=runtime.initial_state_registry,
        persona_sample_seed=spec.persona_sample_seed,
        dynamics=spec.dynamics,
    )
    if not persona_res.profiles:
        raise PfaSimError(f"Scenario {spec.label!r} produced 0 valid test personas")

    fixed_evals_by_scale = _evaluate_scenario_scales(
        spec, scenario_model, persona_res.profiles, scenario_rl1, prepared, runtime, state
    )
    fixed_names = [p.name for p in scenario_rl1.policies]
    fixed_payload = _build_scenario_payload(
        spec,
        scenario_model,
        persona_res,
        scenario_rl1,
        problems_per_episode,
        main_scale,
        fixed_evals_by_scale,
        fixed_evals_by_scale,
        fixed_names,
    )
    if gate_checks and scenarios_out is not None and fitted_models is not None and gates is not None:
        scenarios_out[spec.label] = fixed_payload
        for gate_key, gate_label, rule in gate_checks:
            _enforce_sim_gate(
                gate_key,
                gate_label,
                rule,
                scenarios_out,
                config,
                prepared,
                fitted_models,
                gates,
                runtime,
            )

    if sim_cfg.q_training is None:
        return fixed_payload

    q_cfg = sim_cfg.q_training
    test_users = prepared.test["user_id"].astype(str).unique().tolist()
    train_persona_res = infer_training_profiles_with_summary(
        scenario_model,
        prepared.val,
        test_users=test_users,
        registry=runtime.learner_registry,
        persona_source=spec.persona_source,
        persona_source_registry=runtime.persona_source_registry,
        initial_state=spec.initial_state,
        initial_state_registry=runtime.initial_state_registry,
        persona_sample_seed=spec.train_persona_sample_seed,
        dynamics=spec.dynamics,
    )
    if not train_persona_res.profiles:
        raise PfaSimError(f"Scenario {spec.label!r} produced 0 valid training (val) personas")

    trained_cache: dict[str, Json] = state["scenarios"].setdefault(
        spec.label, {"scales": {}}
    ).setdefault("trained_scales", {})
    trained_evals_by_scale, learning_curves, training_stats = train_and_evaluate_scenario_variants(
        spec,
        scenario_model,
        train_persona_res.profiles,
        prepared.val_difficulties,
        persona_res.profiles,
        prepared.difficulties,
        scenario_rl1,
        q_cfg,
        base_policy_registry=runtime.policy_registry,
        dynamics_registry=runtime.dynamics_registry,
        initial_state_registry=runtime.initial_state_registry,
        trained_cache=trained_cache,
        checkpoint_cb=lambda: save_and_checkpoint(runtime.state_store, state, runtime.guard),
        reward_registry=runtime.reward_registry,
        replay_registry=runtime.replay_registry,
    )
    trained_names = [v.name for v in q_cfg.variants]
    all_names = [*fixed_names, *trained_names]
    merged_evals_by_scale = {
        float(sc): merge_evaluations(
            fixed_evals_by_scale[float(sc)],
            trained_evals_by_scale[float(sc)],
            all_names,
            problems_per_episode,
        )
        for sc in scenario_rl1.hints.sensitivity_scales
    }
    ablation = compute_ablation_summary(
        merged_evals_by_scale,
        fixed_names,
        trained_names,
        q_cfg.baseline_variant,
        scenario_rl1.seeds,
        scenario_rl1.objective_lambda,
    )
    return _build_scenario_payload(
        spec,
        scenario_model,
        persona_res,
        scenario_rl1,
        problems_per_episode,
        main_scale,
        fixed_evals_by_scale,
        merged_evals_by_scale,
        all_names,
        train_persona_res=train_persona_res,
        ablation=ablation,
        learning_curves=learning_curves,
        training_stats=training_stats,
    )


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


def _compare_pair_at_lambdas(
    left_label: str,
    right_label: str,
    left_matrix: Json,
    right_matrix: Json,
    lambda_keys: list[str],
    main_scale: str,
    main_lambda: str,
) -> Json:
    by_scale_lambda: Json = {}
    by_main_lambda: Json = {}
    any_diff = False
    for sc_key, left_lambdas in left_matrix.items():
        right_lambdas = right_matrix[sc_key]
        lam_map: Json = {}
        for lam_key in lambda_keys:
            l_entry = left_lambdas[lam_key]
            r_entry = right_lambdas[lam_key]
            differs = bool(l_entry["groups"] != r_entry["groups"])
            any_diff = any_diff or differs
            lam_map[lam_key] = {
                "differs": differs,
                left_label: l_entry["order"],
                right_label: r_entry["order"],
            }
        by_scale_lambda[sc_key] = lam_map
        by_main_lambda[sc_key] = lam_map[main_lambda]
    return {
        "left_scenario": left_label,
        "right_scenario": right_label,
        "by_scale_lambda": by_scale_lambda,
        "by_scale_at_main_lambda": by_main_lambda,
        "at_main_scale_lambda": bool(by_scale_lambda[main_scale][main_lambda]["differs"]),
        "at_main_lambda_any_scale_differs": any(
            bool(v["differs"]) for v in by_main_lambda.values()
        ),
        "any_scale_lambda_differs": any_diff,
    }


def _collect_scenario_ranking_matrix(
    scale_map: Json,
    lambda_keys: list[str],
    main_lambda: str,
    policy_names: list[str],
) -> tuple[Json, Json, bool, dict[str, bool]]:
    by_scale_main: Json = {}
    by_scale_all_lam: Json = {}
    for sc_key, sc_val in scale_map.items():
        lam_entries = {lk: _scenario_objective_entry(sc_val, lk, policy_names) for lk in lambda_keys}
        by_scale_all_lam[sc_key] = lam_entries
        by_scale_main[sc_key] = lam_entries[main_lambda]
    changed_by_lam = {
        lk: any(
            by_scale_all_lam[sc][lk]["groups"] != next(iter(by_scale_all_lam.values()))[lk]["groups"]
            for sc in by_scale_all_lam
        )
        for lk in lambda_keys
    }
    summaries = [sc_val["objective_lambdas"][main_lambda]["summary"] for sc_val in scale_map.values()]
    reversal = has_strict_pair_reversal(summaries, policy_names, "objective")
    return by_scale_main, by_scale_all_lam, reversal, changed_by_lam


def _analyze_rankings(
    scenarios_out: dict[str, Json],
    sim_cfg: RL1PfaSimConfig,
    rl1_cfg: RL1,
    main_scale: float,
) -> Json:
    names = _all_policy_names(rl1_cfg, sim_cfg)
    main_lambda = str(float(rl1_cfg.objective_lambda))
    lambda_keys = [str(float(lam)) for lam in rl1_cfg.objective_lambdas]
    per_scenario: Json = {}
    per_scenario_matrix: Json = {}
    changed_across_scales: dict[str, bool] = {}
    changed_by_lambda: dict[str, dict[str, bool]] = {lk: {} for lk in lambda_keys}
    reversal_across_scales: dict[str, bool] = {}
    for label, entry in scenarios_out.items():
        by_main, by_all, rev, ch_lam = _collect_scenario_ranking_matrix(
            entry["sensitivity"]["scales"], lambda_keys, main_lambda, names
        )
        per_scenario[label] = by_main
        per_scenario_matrix[label] = by_all
        reversal_across_scales[label] = rev
        for lk, flag in ch_lam.items():
            changed_by_lambda[lk][label] = flag
        changed_across_scales[label] = ch_lam[main_lambda]
    ctrl_lbl, prim_lbl = sim_cfg.control_scenario, sim_cfg.primary_scenario
    by_scale_cmp: Json = {
        sc_key: {
            "differs": per_scenario[prim_lbl][sc_key]["groups"]
            != per_scenario[ctrl_lbl][sc_key]["groups"],
            prim_lbl: per_scenario[prim_lbl][sc_key]["order"],
            ctrl_lbl: per_scenario[ctrl_lbl][sc_key]["order"],
        }
        for sc_key in per_scenario[prim_lbl]
    }
    main_key = str(float(main_scale))
    any_diff = any(bool(v["differs"]) for v in by_scale_cmp.values())
    pair_cmps = {
        f"{p.left_scenario}_vs_{p.right_scenario}": _compare_pair_at_lambdas(
            p.left_scenario,
            p.right_scenario,
            per_scenario_matrix[p.left_scenario],
            per_scenario_matrix[p.right_scenario],
            lambda_keys,
            main_key,
            main_lambda,
        )
        for p in sim_cfg.ranking_comparisons
    }
    stable_note = (
        f"Thu hang objective giua {prim_lbl} va {ctrl_lbl} GIONG NHAU o moi scale, "
        if not any_diff
        else f"Thu hang objective giua {prim_lbl} va {ctrl_lbl} CO KHAC BIET theo scale; "
    ) + (
        "Thu hang THAY DOI giua cac effect scale -> ket luan chon chinh sach phu thuoc gia dinh simulator (L10)."
        if any(changed_across_scales.values())
        else "Thu hang ON DINH qua cac effect scale trong cung kich ban (L10)."
    )
    return {
        "objective_lambda": float(rl1_cfg.objective_lambda),
        "objective_lambdas": [float(lam) for lam in rl1_cfg.objective_lambdas],
        "main_scale": float(main_scale),
        "per_scenario_objective_rankings": per_scenario,
        "per_scenario_scale_lambda_rankings": per_scenario_matrix,
        "objective_ranking_changed_across_scales": changed_across_scales,
        "objective_ranking_changed_across_scales_by_lambda": changed_by_lambda,
        "objective_strict_pair_reversal_across_scales": reversal_across_scales,
        "pfa_main_vs_logistic_static": {
            "by_scale": by_scale_cmp,
            "at_main_scale": bool(by_scale_cmp[main_key]["differs"]),
            "any_scale_differs": any_diff,
        },
        "ranking_comparisons": pair_cmps,
        "ceiling_ac_threshold": CEILING_AC_THRESHOLD,
        "ceiling_flags_at_main_scale": {
            lbl: bool(entry["ceiling_flag"]) for lbl, entry in scenarios_out.items()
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
    scale_headers = " | ".join(f"{p} objective" for p in policies)
    scale_sep = "|---:|" + "---:|" * len(policies) + "---|"
    lines.extend(
        [
            "",
            "#### Sensitivity effect scale (mặc định `λ=0.1`)",
            "",
            f"| Scale | {scale_headers} | Thứ tự mean objective |",
            scale_sep,
        ]
    )
    lam_key = str(float(entry["main_evaluation"]["objective_lambda"]))
    for sc_key, sc_val in entry["sensitivity"]["scales"].items():
        obj_info = sc_val["objective_lambdas"][lam_key]
        s_map = obj_info["summary"]
        vals = " | ".join(_fmt_cell5(s_map[p]["objective"]) for p in policies)
        lines.append(f"| {sc_key} | {vals} | {_ranking_order_str(obj_info['ranking_groups'])} |")
    n_rows = len(entry["main_evaluation"]["per_seed"])
    lines.extend(
        [
            "",
            f"#### Chi tiết {n_rows} dòng `policy × seed` (`scale={entry['main_scale']}`, `λ={entry['main_evaluation']['objective_lambda']}`)",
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


def _fmt_mean_sd(mean_val: float | None, sd_val: float | None) -> str:
    if mean_val is None:
        return "N/A"
    return f"{mean_val:.6f} ± {sd_val:.6f}" if sd_val is not None else f"{mean_val:.6f} ± N/A"


def _build_persona_comparisons(scenarios_out: dict[str, Json], sim_cfg: RL1PfaSimConfig) -> Json:
    comparisons: Json = {}
    for pair in sim_cfg.ranking_comparisons:
        left_lbl, right_lbl = pair.left_scenario, pair.right_scenario
        left_ps = scenarios_out[left_lbl]["persona_summary"]
        right_ps = scenarios_out[right_lbl]["persona_summary"]
        key = f"{left_lbl}_vs_{right_lbl}"
        comparisons[key] = {
            "left_scenario": left_lbl,
            "right_scenario": right_lbl,
            "left_n_personas": left_ps["n_personas"],
            "left_n_excluded": left_ps["n_excluded"],
            "right_n_personas": right_ps["n_personas"],
            "right_n_excluded": right_ps["n_excluded"],
            "ability_mean_diff": float(left_ps["ability_mean"]) - float(right_ps["ability_mean"]),
            "effort_mean_diff": float(left_ps["effort_mean"]) - float(right_ps["effort_mean"]),
        }
    return comparisons


def _append_persona_summary_table(lines: list[str], scenarios_out: dict[str, Json]) -> None:
    lines.extend(
        [
            "### Tổng hợp Persona các kịch bản",
            "",
            "| Kịch bản | Đề/ep | `initial_state` | `persona_source` | Personas | Bị loại | Clipped | Ability (mean ± SD) | Effort (mean ± SD) | `s₀` mean | `f_cross,0` mean |",
            "|---|---:|---|---|---:|---:|---:|---|---|---:|---:|",
        ]
    )
    for label, entry in scenarios_out.items():
        ps = entry["persona_summary"]
        s0 = f"{float(ps['initial_s_mean']):.6f}" if "initial_s_mean" in ps else "N/A"
        f0 = f"{float(ps['initial_f_cross_mean']):.6f}" if "initial_f_cross_mean" in ps else "N/A"
        lines.append(
            f"| `{label}` | {entry['problems_per_episode']} | `{entry['initial_state']}` | "
            f"`{entry['persona_source']}` | {ps['n_personas']} | {ps['n_excluded']} | "
            f"{ps.get('n_ability_clipped', 0)} | "
            f"{_fmt_mean_sd(ps['ability_mean'], ps['ability_sd'])} | "
            f"{_fmt_mean_sd(ps['effort_mean'], ps['effort_sd'])} | {s0} | {f0} |"
        )
    lines.append("")


def _append_ranking_matrix_markdown(lines: list[str], ra: Json, payload: Json) -> None:
    lambda_keys = [str(float(lam)) for lam in ra["objective_lambdas"]]
    lines.extend(
        [
            "## 3. Thứ hạng objective và cờ đổi hạng",
            "",
            f"- Đổi hạng giữa các scale (`λ={ra['objective_lambda']}`): `{json.dumps(ra['objective_ranking_changed_across_scales'])}`",
            f"- Đổi hạng giữa các scale theo từng `λ`: `{json.dumps(ra['objective_ranking_changed_across_scales_by_lambda'])}`",
            f"- Đảo chiều cặp strict giữa các scale: `{json.dumps(ra['objective_strict_pair_reversal_across_scales'])}`",
            f"- Cờ trần (AC tại `scale={ra['main_scale']}` >= 97% ở cả 4 chính sách, chỉ ghi hạn chế): `{json.dumps(ra['ceiling_flags_at_main_scale'])}`",
            f"- So `{payload['resolved_config']['rl1']['pfa_sim']['primary_scenario']}` vs `{payload['resolved_config']['rl1']['pfa_sim']['control_scenario']}`: `{json.dumps(ra['pfa_main_vs_logistic_static'])}`",
            f"- Kết luận L10: {ra['l10_conclusion_note']}",
        ]
    )
    for pair_key, cmp_res in ra.get("ranking_comparisons", {}).items():
        lines.append(
            f"- So sánh cấu hình `{pair_key}` (`at_main_scale_lambda={cmp_res['at_main_scale_lambda']}`, "
            f"`at_main_lambda_any_scale_differs={cmp_res['at_main_lambda_any_scale_differs']}`, "
            f"`any_scale_lambda_differs={cmp_res['any_scale_lambda_differs']}`)"
        )
    lam_headers = " | ".join(f"`λ={lk}`" for lk in lambda_keys)
    lines.extend(["", f"| Kịch bản | Scale | {lam_headers} |", "|---|---:|" + "---|" * len(lambda_keys)])
    for lbl, sc_map in ra["per_scenario_scale_lambda_rankings"].items():
        for sc_key, lam_map in sc_map.items():
            cells = " | ".join(lam_map[lk]["order"] for lk in lambda_keys)
            lines.append(f"| {lbl} | {sc_key} | {cells} |")


def _append_problem_order_tables(lines: list[str], scenarios_out: dict[str, Json], policies: list[str]) -> None:
    lines.extend(["", "## 4. Động lực theo thứ tự đề trong episode (AC%, `scale=1`)", ""])
    grouped: dict[int, list[tuple[str, Json]]] = {}
    for lbl, entry in scenarios_out.items():
        grouped.setdefault(int(entry["problems_per_episode"]), []).append((lbl, entry))
    multiple_lengths = len(grouped) > 1
    for ep_len, items in grouped.items():
        if multiple_lengths:
            lines.extend([f"### Kịch bản {ep_len} đề (`Đề 1…{ep_len}`)", ""])
        orders = [str(i) for i in range(1, ep_len + 1)]
        header = "| Kịch bản | Policy | " + " | ".join(f"Đề {o}" for o in orders) + " | Δ(Đề cuối − Đề 1) điểm % |"
        sep = "|---|---|" + "---:|" * (len(orders) + 1)
        lines.extend([header, sep])
        for lbl, entry in items:
            by_order = entry["ac_by_problem_order"]["summary"]
            for p in policies:
                p_map = by_order[p]["problem_orders"]
                cells = " | ".join(_pct_cell(p_map[o]) for o in orders)
                delta = _pct_cell(by_order[p]["delta_last_minus_first"])
                lines.append(f"| {lbl} | {p} | {cells} | {delta} |")
        lines.append("")


def _build_markdown_report(payload: Json, rl1_cfg: RL1, sim_cfg: RL1PfaSimConfig) -> str:
    policies = _all_policy_names(rl1_cfg, sim_cfg)
    gates = payload["reproducibility_gates"]
    notes = payload["notes"]
    lines = [
        "# RL-1 — Mô phỏng PFA mở rộng (`rl1-pfa-sim`)",
        "",
        f"- Nguồn dữ liệu: `{payload['source']}` (seed `{payload['seed']}`), git `{payload['git_sha']}`.",
        f"- {notes['l9']}",
        f"- {notes['l10']}",
    ]
    if "l11" in notes:
        lines.append(f"- {notes['l11']}")
    if "l12" in notes:
        lines.append(f"- {notes['l12']}")
    if "g1" in notes:
        lines.append(f"- {notes['g1']}")
    lines.extend(
        [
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
    )
    _append_persona_summary_table(lines, payload["scenarios"])
    for label, entry in payload["scenarios"].items():
        _append_scenario_markdown(lines, label, entry, policies)
    _append_ranking_matrix_markdown(lines, payload["ranking_analysis"], payload)
    _append_problem_order_tables(lines, payload["scenarios"], policies)
    append_gd4_ablation_markdown(lines, payload["scenarios"])
    return "\n".join(lines)


def _collect_sim_metrics(payload: Json) -> Metrics:
    metrics: Metrics = {}
    gates = payload["reproducibility_gates"]
    for gate_name, gate_val in gates.items():
        metrics[f"gate.{gate_name}.passed"] = 1.0 if gate_val["passed"] else 0.0
    ra = payload["ranking_analysis"]
    metrics["ranking.pfa_main_vs_logistic_static.at_main_scale"] = (
        1.0 if ra["pfa_main_vs_logistic_static"]["at_main_scale"] else 0.0
    )
    metrics["ranking.pfa_main_vs_logistic_static.any_scale_differs"] = (
        1.0 if ra["pfa_main_vs_logistic_static"]["any_scale_differs"] else 0.0
    )
    for pair_key, cmp_res in ra.get("ranking_comparisons", {}).items():
        metrics[f"ranking.{pair_key}.any_scale_lambda_differs"] = (
            1.0 if cmp_res["any_scale_lambda_differs"] else 0.0
        )
    for lbl, entry in payload["scenarios"].items():
        last_order = str(entry["problems_per_episode"])
        metrics[f"{lbl}.n_personas"] = float(entry["n_personas"])
        metrics[f"{lbl}.n_excluded_personas"] = float(entry["n_excluded_personas"])
        metrics[f"{lbl}.n_ability_clipped"] = float(entry.get("n_ability_clipped", 0))
        metrics[f"{lbl}.ceiling_flag"] = 1.0 if entry.get("ceiling_flag", False) else 0.0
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
        gates = sim_cfg.reproducibility.scenario_gates()
        if gates:
            return float(gates[0][2].scale)
    scales = [float(s) for s in rl1_cfg.hints.sensitivity_scales]
    return 1.0 if 1.0 in scales else scales[0]


def _enforce_sim_gate(
    gate_key: str,
    gate_label: str,
    rule: ScenarioSimReproducibilityConfig,
    scenarios_out: dict[str, Json],
    config: ExperimentConfig,
    prepared: _PreparedSimData,
    fitted_models: dict[str, tuple[LearnerModel, float]],
    gates: Json,
    runtime: _SimRuntime,
) -> None:
    gate_res = _check_sim_reproducibility_gate(scenarios_out[rule.scenario]["sensitivity"], rule)
    gates[gate_key] = gate_res
    if not gate_res["passed"]:
        failed = _base_payload("FAILED", config, prepared, fitted_models, gates, runtime.git_sha)
        failed["scenarios"] = scenarios_out
        _write_sim_artifacts(runtime, failed)
        raise PfaSimReproducibilityError(
            f"{gate_label} failed: " + "; ".join(gate_res["failure_reasons"])
        )


def _execute_scenarios_with_gates(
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
    repro = sim_cfg.reproducibility
    gate_specs = repro.scenario_gates() if repro is not None else []
    scenarios_out: dict[str, Json] = {}
    for label in run_order:
        spec = scenario_specs[label]
        matching_gates = [g for g in gate_specs if g[2].scenario == label]
        scenarios_out[label] = _run_scenario(
            spec,
            fitted_models[spec.model][0],
            config,
            prepared,
            runtime,
            state,
            main_scale,
            gate_checks=matching_gates,
            scenarios_out=scenarios_out,
            fitted_models=fitted_models,
            gates=gates,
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
    initial_state_registry: InitialStateRegistry | None = None,
    persona_source_registry: PersonaSourceRegistry | None = None,
    reward_registry: RewardRegistry | None = None,
    replay_registry: ReplayRegistry | None = None,
    tables: tuple[pd.DataFrame, pd.DataFrame] | None = None,
) -> tuple[Metrics, Path]:
    """Run Stage 3/4 PFA simulation scenarios with reproducibility gates and blackout checkpointing."""
    if config.rl1 is None or config.rl1.pfa_sim is None:
        raise PfaSimError("RL1 pfa_sim configuration is required")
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
        initial_state_registry=initial_state_registry or default_initial_state_registry(),
        persona_source_registry=persona_source_registry or default_persona_source_registry(),
        reward_registry=reward_registry,
        replay_registry=replay_registry,
    )
    prepared = _prepare_sim_data(config, dataset_path, tables)
    state = _load_or_init_state(runtime.state_store, config)
    fitted_models, gates = _fit_models_and_check_gate_a(sim_cfg, config, prepared, runtime, state)
    main_scale = _resolve_main_scale(rl1_cfg, sim_cfg)
    scenarios_out = _execute_scenarios_with_gates(
        sim_cfg, config, prepared, runtime, state, fitted_models, gates, main_scale
    )
    payload = _base_payload("FINISHED", config, prepared, fitted_models, gates, runtime.git_sha)
    payload["scenarios"] = scenarios_out
    payload["persona_comparisons"] = _build_persona_comparisons(scenarios_out, sim_cfg)
    payload["ranking_analysis"] = _analyze_rankings(scenarios_out, sim_cfg, rl1_cfg, main_scale)
    report_text = _build_markdown_report(payload, rl1_cfg, sim_cfg)
    artifact = _write_sim_artifacts(runtime, payload, report_text)
    return _collect_sim_metrics(payload), artifact


class RL1PfaSimRun(RunLifecycle):
    """RunLifecycle executor for kind='rl1-pfa-sim'."""

    def __init__(
        self,
        services: Services,
        policy_registry: PolicyRegistry,
        guard: BlackoutGuard | None = None,
        learner_registry: LearnerRegistry | None = None,
        dynamics_registry: DynamicsRegistry | None = None,
        initial_state_registry: InitialStateRegistry | None = None,
        persona_source_registry: PersonaSourceRegistry | None = None,
    ) -> None:
        super().__init__(services)
        self.policy_registry = policy_registry
        self.guard = guard
        self.learner_registry = learner_registry
        self.dynamics_registry = dynamics_registry
        self.initial_state_registry = initial_state_registry
        self.persona_source_registry = persona_source_registry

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
            initial_state_registry=self.initial_state_registry,
            persona_source_registry=self.persona_source_registry,
        )

