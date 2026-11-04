import json

from gx.rl1.data import describe_train, prepare, read_table, synthetic
from gx.rl1.evaluation import POLICIES, evaluate, sensitivity
from gx.rl1.model import fit, test_profiles, validate_model
from gx.run import write_json


def cell(value):
    if value["mean"] is None:
        return "N/A"
    return (
        f"{value['mean']:.4f} ± {value['std']:.4f}"
        if value["std"] is not None
        else f"{value['mean']:.4f} ± N/A"
    )


def run_experiment(config, dataset_path, directory, tracker):
    if dataset_path is None:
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
    model = fit(train)
    val_metrics = validate_model(model, validation)
    descriptive = describe_train(frame, attempts)
    profiles = test_profiles(model, test)
    # Difficulty distribution sampled from held-out users' observed problems.
    difficulties = test[["problem_id", "difficulty"]].drop_duplicates().difficulty.tolist()
    evaluation = evaluate(model, profiles, difficulties, config.rl1)
    sensitivity_result = sensitivity(model, profiles, difficulties, config.rl1)
    artifact = directory / "artifact"
    artifact.mkdir()
    for name, value in [
        ("learner_model", model.to_dict()),
        ("descriptive_train", descriptive),
        ("validation", val_metrics),
        ("evaluation", evaluation),
        ("sensitivity", sensitivity_result),
    ]:
        write_json(artifact / f"{name}.json", value)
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
        "| Policy | AC rate | Meaningful failures to AC (solved only) | Mean hint / decision | Dropout |",
        "|---|---:|---:|---:|---:|",
    ]
    for policy in POLICIES:
        row = evaluation["summary"][policy]
        report.append(
            f"| {policy} | "
            + " | ".join(
                cell(row[m]) for m in ["ac_rate", "meaningful_to_ac", "mean_hint", "dropout_rate"]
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
    with (artifact / "REPORT.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(report) + "\n")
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
