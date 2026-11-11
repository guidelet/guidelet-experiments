import json
from pathlib import Path

import pandas as pd

from gx.config import ExperimentConfig
from gx.ports import Json, Metrics, Storage, Tracking
from gx.rl1.data import describe_train, prepare, read_table, synthetic
from gx.rl1.evaluation import evaluate, objective_sensitivity, sensitivity
from gx.rl1.model import LearnerFitError, fit, infer_test_profiles, validate_model
from gx.run import RunLifecycle


def cell(value: Json) -> str:
    if value["mean"] is None:
        return "N/A"
    return (
        f"{value['mean']:.4f} ± {value['std']:.4f}"
        if value["std"] is not None
        else f"{value['mean']:.4f} ± N/A"
    )


def run_experiment(
    config: ExperimentConfig,
    dataset_path: Path | None,
    directory: Path,
    tracker: Tracking,
    *,
    tables: tuple[pd.DataFrame, pd.DataFrame] | None = None,
    storage: Storage | None = None,
) -> tuple[Metrics, Path]:
    assert config.rl1 is not None
    if storage is None:
        from gx.composition import default_storage

        storage = default_storage()
    if tables is not None:
        attempts, problems = tables
        source_label = "DỮ LIỆU GIẢ — injected test fixture"
    elif dataset_path is None:
        attempts, problems = synthetic(config.seed)
        source_label = "DỮ LIỆU GIẢ — chờ snapshot HF; không phải kết quả CodeNet"
    else:
        attempts = read_table(dataset_path / config.rl1.attempts_file)
        problems = read_table(dataset_path / config.rl1.problems_file)
        source_label = f"HF {config.dataset.repo} @ {config.dataset.revision}"
    frame = prepare(attempts, problems)
    train = frame[frame.split == "train"].copy()
    validation = frame[frame.split == "val"].copy()
    test = frame[frame.split == "test"].copy()
    try:
        model = fit(train, config.rl1.learner_fit)
    except LearnerFitError as error:
        diagnostic_path = directory / "fit_diagnostics.json"
        storage.write_json(diagnostic_path, {"stage": error.stage, **error.diagnostics})
        tracker.artifact(diagnostic_path)
        raise
    val_metrics = validate_model(model, validation)
    descriptive = describe_train(frame, attempts)
    profiles = infer_test_profiles(model, test)
    # Difficulty distribution sampled from held-out users' observed problems.
    difficulties = test[["problem_id", "difficulty"]].drop_duplicates().difficulty.tolist()
    evaluation = evaluate(model, profiles, difficulties, config.rl1)
    sensitivity_result = sensitivity(model, profiles, difficulties, config.rl1)
    artifact = directory / "artifact"
    storage.mkdir(artifact)
    for name, value in [
        ("learner_model", model.to_dict()),
        ("fit_diagnostics", model.fit_diagnostics),
        ("descriptive_train", descriptive),
        ("validation", val_metrics),
        ("evaluation", evaluation),
        ("sensitivity", sensitivity_result),
    ]:
        storage.write_json(artifact / f"{name}.json", value)
    report = [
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
        report.append(
            f"| {policy} | "
            + " | ".join(
                cell(row[m])
                for m in ["ac_rate", "meaningful_to_ac", "mean_hint", "dropout_rate", "objective"]
            )
            + " |"
        )
    report.extend(
        [
            "",
            "Mean ± sample SD across seeds; each seed includes all personas and equal problem count.",
            "AC is not is_meaningful under the snapshot definition; counts are failed meaningful trials before AC.",
            "Dropout means no AC within simulator limits, not an observed causal decision to quit.",
            "",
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
            "## Sensitivity",
            f"AC-rate ranking changed: {sensitivity_result['ranking_changed']}",
            "Ties sorted alphabetically; small rank changes may reflect Monte Carlo noise.",
        ]
    )
    for scale, value in sensitivity_result["scales"].items():
        ranking = " > ".join(" = ".join(group) for group in value["ranking_groups"])
        report.append(f"- effect scale {scale}: {ranking}")
    report.append(
        f"Strict pair reversal across scales: {sensitivity_result['strict_pair_reversal']}"
    )
    report.extend(
        [
            "",
            "Full metrics for every scale and seed: sensitivity.json.",
            "Limitations: hint effects unobserved, conditional test personas, Poisson assumption,",
            "attempt-selection/censoring and synthetic-data gap. See docs/rl1_model.md.",
        ]
    )
    report.extend(
        [
            "",
            f"## Objective = AC_rate − lambda × mean_hint_level (default lambda={config.rl1.objective_lambda})",
        ]
    )
    for weight, result in objective_sensitivity(evaluation, config.rl1.objective_lambdas).items():
        groups = result["ranking_groups"]
        order = " > ".join(" = ".join(group) for group in groups)
        report.append(f"- lambda {weight}: {order}")
    report.append(
        "Objective SD is computed across per-seed objectives, retaining AC/hint covariance."
    )
    storage.write_text(artifact / "REPORT.md", "\n".join(report) + "\n")
    for path in sorted(artifact.iterdir()):
        tracker.artifact(path)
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
    return metrics, artifact


class RL1Run(RunLifecycle):
    def work(
        self, config: ExperimentConfig, dataset: Path | None, directory: Path, tracker: Tracking
    ) -> tuple[Metrics, Path]:
        return run_experiment(config, dataset, directory, tracker, storage=self.services.storage)
