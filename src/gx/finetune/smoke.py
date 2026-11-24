import json
import subprocess
import sys
from pathlib import Path

from filelock import FileLock

from gx.hintdata.teacher.adapters import atomic_write

from .domain import Dataset, StrategyName, TrainingConfig
from .storage import read_json
from .throughput import SmokePlan, SmokeTrial, choose, needs_qlora, validation_problems

OOM_EXIT = 42


def _trial(
    recipe: TrainingConfig,
    identity: dict[str, object],
    method: StrategyName,
    batch: int,
    config_path: Path,
    data_path: Path,
    output: Path,
) -> SmokeTrial:
    trial_root = output / method / f"micro-{batch}"
    oom_path = trial_root / "oom_trial.json"
    stamp = {**identity, "strategy": method, "micro_batch": batch}
    if oom_path.exists():
        if read_json(oom_path) != stamp:
            raise ValueError("Recorded OOM belongs to a different smoke run")
    else:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "gx.finetune",
                "probe",
                "--config",
                str(config_path),
                "--data-dir",
                str(data_path),
                "--output-dir",
                str(trial_root),
                "--micro-batch",
                str(batch),
                "--strategy",
                method,
            ],
            check=False,
        )
        if completed.returncode == OOM_EXIT:
            atomic_write(oom_path, (json.dumps(stamp), "\n"))
        else:
            completed.check_returncode()
            report = read_json(trial_root / "training_manifest.json")
            if report["status"] != "smoke_complete" or report["global_step"] != recipe.smoke_steps:
                raise RuntimeError(f"Smoke {method} microbatch {batch} did not complete")
            return SmokeTrial.model_validate_json(
                json.dumps(
                    {
                        "strategy": method,
                        "micro_batch": batch,
                        "status": "ok",
                        **{
                            key: report[key]
                            for key in (
                                "tokens_per_second",
                                "peak_vram_reserved_bytes",
                                "eval_seconds",
                                "work_by_problem",
                                "attention_implementation",
                                "attention_checks",
                            )
                        },
                    }
                ),
                strict=True,
            )
    return SmokeTrial(strategy=method, micro_batch=batch, status="oom")


def run_smoke(
    config: TrainingConfig,
    dataset: Dataset,
    git_sha: str,
    config_path: Path,
    data_path: Path,
    output: Path,
) -> SmokePlan:
    output.mkdir(parents=True, exist_ok=True)
    identity: dict[str, object] = {
        "git_sha": git_sha,
        "sft_sha256": dataset.sha256,
        "recipe": config.model_dump(mode="json"),
    }
    with FileLock(output / ".smoke.lock", timeout=0):
        trials = [
            _trial(config, identity, config.strategy, batch, config_path, data_path, output)
            for batch in config.throughput_rule.micro_batches
        ]
        if needs_qlora(config, trials):
            trials.extend(
                _trial(
                    config,
                    identity,
                    config.throughput_rule.fallback_strategy,
                    batch,
                    config_path,
                    data_path,
                    output,
                )
                for batch in config.throughput_rule.micro_batches
            )
        plan = SmokePlan(
            git_sha=git_sha,
            sft_sha256=dataset.sha256,
            recipe=config,
            trials=trials,
            selection=choose(config, trials, validation_problems(dataset)),
        )
        atomic_write(output / "smoke_plan.json", (plan.model_dump_json(indent=2), "\n"))
        return plan
