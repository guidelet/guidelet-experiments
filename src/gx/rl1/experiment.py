import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from gx.blackout import BlackoutGuard, JsonStateStore
from gx.config import ExperimentConfig, LearnerFitConfig
from gx.ports import Clock, Json, Metrics, ResumableState, Storage, Tracking, TrackingStore
from gx.rl1.data import describe_train, prepare, read_table, synthetic
from gx.rl1.diagnostics import collect_diagnostic_metrics, run_prior_failures_diagnostic
from gx.rl1.evaluation import evaluate, objective_sensitivity, sensitivity
from gx.rl1.model import (
    LearnerFitError,
    LearnerModel,
    LearnerRegistry,
    fit,
    infer_test_profiles,
    validate_model,
)
from gx.rl1.policies import PolicyRegistry
from gx.run import RunLifecycle, Services


def cell(value: Json) -> str:
    if value["mean"] is None:
        return "N/A"
    return (
        f"{value['mean']:.4f} ± {value['std']:.4f}"
        if value["std"] is not None
        else f"{value['mean']:.4f} ± N/A"
    )


def _load_tables(
    config: ExperimentConfig,
    dataset_path: Path | None,
    tables: tuple[pd.DataFrame, pd.DataFrame] | None,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    assert config.rl1 is not None
    if tables is not None:
        return tables[0], tables[1], "DỮ LIỆU GIẢ — injected test fixture"
    if dataset_path is None:
        attempts, problems = synthetic(config.seed)
        return attempts, problems, "DỮ LIỆU GIẢ — chờ snapshot HF; không phải kết quả CodeNet"
    attempts = read_table(dataset_path / config.rl1.attempts_file)
    problems = read_table(dataset_path / config.rl1.problems_file)
    return attempts, problems, f"HF {config.dataset.repo} @ {config.dataset.revision}"


def _fit_learner(
    train: pd.DataFrame,
    settings: LearnerFitConfig,
    directory: Path,
    storage: Storage,
    tracker: Tracking,
    *,
    learner: str = "logistic",
    registry: LearnerRegistry | None = None,
) -> LearnerModel:
    try:
        if learner == "logistic" and registry is None:
            return fit(train, settings)
        return fit(train, settings, learner=learner, registry=registry)
    except LearnerFitError as error:
        diagnostic_path = directory / "fit_diagnostics.json"
        storage.write_json(diagnostic_path, {"stage": error.stage, **error.diagnostics})
        tracker.artifact(diagnostic_path)
        raise


def _build_rl1_summary_section(
    source_label: str,
    config: ExperimentConfig,
    profiles: Sequence[object],
    evaluation: Json,
) -> list[str]:
    assert config.rl1 is not None
    lines = [
        "# RL-1 baseline report",
        "",
        source_label,
        "",
        "Global learner model fit: train only; validation: unseen val users.",
        "Simulation personas inferred conditionally from test, with global parameters frozen.",
        "Hint effects are assumptions; no causal estimate or trained RL policy.",
        "",
        f"Seeds: {config.rl1.seeds}; test personas: {len(profiles)}.",
        "",
        "| Policy | AC rate | Meaningful failures to AC (solved only) | Mean hint / decision | Dropout | Objective |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for policy in [spec.name for spec in config.rl1.policies]:
        row = evaluation["summary"][policy]
        lines.append(
            f"| {policy} | "
            + " | ".join(
                cell(row[m])
                for m in ["ac_rate", "meaningful_to_ac", "mean_hint", "dropout_rate", "objective"]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "Mean ± sample SD across seeds; each seed includes all personas and equal problem count.",
            "AC is not is_meaningful under the snapshot definition; counts are failed meaningful trials before AC.",
            "Dropout means no AC within simulator limits, not an observed causal decision to quit.",
            "",
        ]
    )
    return lines


def _build_rl1_sensitivity_section(
    config: ExperimentConfig,
    evaluation: Json,
    sensitivity_result: Json,
) -> list[str]:
    assert config.rl1 is not None
    lines = [
        "## Sensitivity",
        f"AC-rate ranking changed: {sensitivity_result['ranking_changed']}",
        "Ties sorted alphabetically; small rank changes may reflect Monte Carlo noise.",
    ]
    for scale, value in sensitivity_result["scales"].items():
        ranking = " > ".join(" = ".join(group) for group in value["ranking_groups"])
        lines.append(f"- effect scale {scale}: {ranking}")
    lines.extend(
        [
            f"Strict pair reversal across scales: {sensitivity_result['strict_pair_reversal']}",
            "",
            "Full metrics for every scale and seed: sensitivity.json.",
            "Limitations: hint effects unobserved, conditional test personas, Poisson assumption,",
            "attempt-selection/censoring and synthetic-data gap. See docs/rl1_model.md.",
            "",
            f"## Objective = AC_rate − lambda × mean_hint_level (default lambda={config.rl1.objective_lambda})",
        ]
    )
    for weight, result in objective_sensitivity(evaluation, config.rl1.objective_lambdas).items():
        groups = result["ranking_groups"]
        order = " > ".join(" = ".join(group) for group in groups)
        lines.append(f"- lambda {weight}: {order}")
    lines.append(
        "Objective SD is computed across per-seed objectives, retaining AC/hint covariance."
    )
    return lines


def _build_rl1_report(
    source_label: str,
    config: ExperimentConfig,
    profiles: Sequence[object],
    evaluation: Json,
    sensitivity_result: Json,
    val_metrics: Metrics,
    descriptive: Json,
) -> str:
    report = _build_rl1_summary_section(source_label, config, profiles, evaluation)
    report.extend(
        [
            "## Validation",
            "```json",
            json.dumps(val_metrics, indent=2),
            "```",
            "",
            "## Descriptive statistics (train only)",
            "```json",
            json.dumps(descriptive, ensure_ascii=False, indent=2),
            "```",
            "",
        ]
    )
    report.extend(_build_rl1_sensitivity_section(config, evaluation, sensitivity_result))
    return "\n".join(report) + "\n"


def _save_artifacts(
    storage: Storage,
    tracker: Tracking,
    artifact: Path,
    model: LearnerModel,
    descriptive: Json,
    val_metrics: Metrics,
    evaluation: Json,
    sensitivity_result: Json,
    report_text: str,
) -> None:
    storage.mkdir(artifact)
    model_obj = model
    for name, value in [
        ("learner_model", model_obj.to_dict()),
        ("fit_diagnostics", model_obj.fit_diagnostics),
        ("descriptive_train", descriptive),
        ("validation", val_metrics),
        ("evaluation", evaluation),
        ("sensitivity", sensitivity_result),
    ]:
        storage.write_json(artifact / f"{name}.json", value)
    storage.write_text(artifact / "REPORT.md", report_text)
    for path in sorted(artifact.iterdir()):
        tracker.artifact(path)


def _collect_metrics(
    train: pd.DataFrame,
    profiles: Sequence[object],
    val_metrics: Metrics,
    sensitivity_result: Json,
    evaluation: Json,
) -> Metrics:
    metrics = {
        **val_metrics,
        "train_rows": len(train),
        "test_personas": len(profiles),
        "train_dropout_observed": float(
            1 - train.groupby(["user_id", "problem_id"]).ac.max().mean()
        ),
        "sensitivity_ranking_changed": int(sensitivity_result["ranking_changed"]),
    }
    for policy, row in evaluation["summary"].items():
        for name, value in row.items():
            if value["mean"] is not None:
                metrics[f"{policy}.{name}.mean"] = value["mean"]
            if value["std"] is not None:
                metrics[f"{policy}.{name}.std"] = value["std"]
    return metrics


def run_experiment(
    config: ExperimentConfig,
    dataset_path: Path | None,
    directory: Path,
    tracker: Tracking,
    storage: Storage,
    registry: PolicyRegistry,
    *,
    learner_registry: LearnerRegistry | None = None,
    tables: tuple[pd.DataFrame, pd.DataFrame] | None = None,
) -> tuple[Metrics, Path]:
    assert config.rl1 is not None
    attempts, problems, source_label = _load_tables(config, dataset_path, tables)
    frame = prepare(attempts, problems)
    train = frame[frame.split == "train"].copy()
    validation = frame[frame.split == "val"].copy()
    test = frame[frame.split == "test"].copy()

    model = _fit_learner(
        train,
        config.rl1.learner_fit,
        directory,
        storage,
        tracker,
        learner=config.rl1.learner.name,
        registry=learner_registry,
    )
    val_metrics = validate_model(model, validation, registry=learner_registry)
    descriptive = describe_train(frame, attempts)
    profiles = infer_test_profiles(model, test, registry=learner_registry)
    difficulties = test[["problem_id", "difficulty"]].drop_duplicates().difficulty.tolist()

    evaluation = evaluate(model, profiles, difficulties, config.rl1, registry)
    sensitivity_result = sensitivity(model, profiles, difficulties, config.rl1, registry)

    artifact = directory / "artifact"
    report_text = _build_rl1_report(
        source_label, config, profiles, evaluation, sensitivity_result, val_metrics, descriptive
    )
    _save_artifacts(
        storage, tracker, artifact, model, descriptive, val_metrics, evaluation, sensitivity_result, report_text
    )
    metrics = _collect_metrics(train, profiles, val_metrics, sensitivity_result, evaluation)
    return metrics, artifact


class RL1Run(RunLifecycle):
    def __init__(
        self,
        services: Services,
        policy_registry: PolicyRegistry,
        learner_registry: LearnerRegistry | None = None,
    ) -> None:
        super().__init__(services)
        self.policy_registry = policy_registry
        self.learner_registry = learner_registry

    def work(
        self, config: ExperimentConfig, dataset: Path | None, directory: Path, tracker: Tracking
    ) -> tuple[Metrics, Path]:
        assert config.rl1 is not None
        return run_experiment(
            config,
            dataset,
            directory,
            tracker,
            self.services.storage,
            self.policy_registry,
            learner_registry=self.learner_registry,
        )


def _bind_guard(guard: BlackoutGuard | None, store: TrackingStore, run_id: str) -> None:
    if guard is None:
        return
    if guard.tracking is None:
        guard.tracking = store
    if guard.run_id is None:
        guard.run_id = run_id


def save_and_checkpoint(
    state_store: ResumableState,
    state: Json,
    guard: BlackoutGuard | None,
) -> None:
    """Persist checkpoint state and run BlackoutGuard pause/reload hook when present."""
    state_store.save_state(state)
    if guard is None:
        return
    holder: list[Json] = [state]

    def _save() -> None:
        if holder:
            state_store.save_state(holder[0])

    def _release() -> None:
        holder.clear()

    def _reload() -> None:
        reloaded = state_store.load_state()
        holder.append(reloaded)
        state.clear()
        state.update(reloaded)

    guard.checkpoint(save=_save, release=_release, reload=_reload)


def _load_bounded_checkpoint(payload: Json) -> tuple[LearnerModel, float]:
    raw_model = payload.get("bounded_model")
    if not isinstance(raw_model, dict):
        raise TypeError("Invalid bounded_fit_state.json: bounded_model must be dict")
    return LearnerModel(**raw_model), float(payload["bounded_seconds"])


def _checkpoint_between_fits(
    guard: BlackoutGuard | None,
    directory: Path,
    bounded_model: LearnerModel,
    bounded_seconds: float,
) -> tuple[LearnerModel, float]:
    if guard is None:
        return bounded_model, bounded_seconds
    state_store = JsonStateStore(directory / "bounded_fit_state.json")
    holder: list[tuple[LearnerModel, float]] = [(bounded_model, bounded_seconds)]

    def _save() -> None:
        model_obj, elapsed = holder[0]
        state_store.save_state({"bounded_model": model_obj.to_dict(), "bounded_seconds": elapsed})

    def _release() -> None:
        holder.clear()

    def _reload() -> None:
        loaded = state_store.load_state()
        if "bounded_model" not in loaded:
            raise RuntimeError("Missing bounded_fit_state.json during BlackoutGuard resume")
        holder.append(_load_bounded_checkpoint(loaded))

    guard.checkpoint(save=_save, release=_release, reload=_reload)
    return holder[0]


def run_diagnostic_experiment(
    config: ExperimentConfig,
    dataset_path: Path | None,
    directory: Path,
    tracker: Tracking,
    storage: Storage,
    git_sha: str,
    *,
    clock: Clock,
    guard: BlackoutGuard | None = None,
    tables: tuple[pd.DataFrame, pd.DataFrame] | None = None,
) -> tuple[Metrics, Path]:
    """Run train-only bounded vs relaxed b_a diagnostic and persist diagnostics.json."""
    assert config.rl1 is not None
    attempts, problems, source_label = _load_tables(config, dataset_path, tables)
    if "difficulty" not in problems.columns:
        raise ValueError(
            "Snapshot 'problems' table requires 'difficulty' column (derived from HF staging). "
            f"Columns observed: {list(problems.columns)}"
        )
    frame = prepare(attempts, problems)
    train = frame[frame.split == "train"].copy()

    def _pre_fit_checkpoint() -> None:
        if guard is not None:
            guard.checkpoint(save=lambda: None, release=lambda: None, reload=lambda: None)

    report = run_prior_failures_diagnostic(
        train,
        config.rl1.learner_fit,
        config.rl1.diagnostic.relaxed_b_a_bounds,
        clock=clock,
        fit_fn=lambda data, settings: _fit_learner(data, settings, directory, storage, tracker),
        before_bounded_fit=_pre_fit_checkpoint,
        after_bounded_fit=lambda model, secs: _checkpoint_between_fits(
            guard, directory, model, secs
        ),
    )
    dataset_revision = (
        config.dataset.revision if config.dataset.source == "hf" else config.dataset.source
    )
    payload: Json = {
        **asdict(report),
        "git_sha": git_sha,
        "dataset_repo": config.dataset.repo,
        "dataset_revision": dataset_revision,
        "seed": config.seed,
        "source": source_label,
    }
    artifact = directory / "artifact"
    storage.mkdir(artifact)
    diag_path = artifact / "diagnostics.json"
    storage.write_json(diag_path, payload)
    tracker.artifact(diag_path)
    return collect_diagnostic_metrics(report), artifact


class RL1DiagnosticRun(RunLifecycle):
    """RunLifecycle executor for kind='rl1-diagnostic'."""

    def __init__(self, services: Services, guard: BlackoutGuard | None = None) -> None:
        super().__init__(services)
        self.guard = guard

    def work(
        self, config: ExperimentConfig, dataset: Path | None, directory: Path, tracker: Tracking
    ) -> tuple[Metrics, Path]:
        assert config.rl1 is not None
        self.services.store.tag(tracker.run_id, "run_kind", config.kind)
        _bind_guard(self.guard, self.services.store, tracker.run_id)
        git_sha = str(self.services.runtime.git_state(self.services.root)["commit"])
        return run_diagnostic_experiment(
            config,
            dataset,
            directory,
            tracker,
            self.services.storage,
            git_sha,
            clock=self.services.clock,
            guard=self.guard,
        )
