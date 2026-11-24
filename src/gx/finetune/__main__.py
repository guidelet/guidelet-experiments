import argparse
import json
import logging
import signal
import subprocess
from pathlib import Path
from threading import Event

import yaml
from filelock import FileLock, Timeout

from gx.composition import default_clock, default_runtime
from gx.hosts import BlackoutPolicy, load_host_registry
from gx.registry import Registry

from .adapter import TransformersLoRA, TransformersQLoRA
from .audit import verify_teacher_prompt
from .domain import load_config, load_dataset
from .job import TrainingJob, TrainingStrategy, TrialOOM
from .publish import publish_run
from .smoke import OOM_EXIT, run_smoke
from .storage import LocalRunStore
from .throughput import resolve_plan

logger = logging.getLogger(__name__)


def training_strategies() -> Registry[TrainingStrategy]:
    registry: Registry[TrainingStrategy] = Registry()
    registry.register("transformers_bf16_lora", TransformersLoRA())
    registry.register("transformers_qlora", TransformersQLoRA())
    return registry


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Train and resume the pinned M2 C-ft adapter")
    parser.add_argument("command", choices=("audit", "smoke", "probe", "train", "publish"))
    parser.add_argument("--config", type=Path, default=Path("configs/finetune/qlora-c-ft.yaml"))
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--smoke-plan", type=Path)
    parser.add_argument("--micro-batch", type=int)
    parser.add_argument("--strategy", choices=("transformers_bf16_lora", "transformers_qlora"))
    args = parser.parse_args()
    if args.command != "publish" and args.data_dir is None:
        parser.error("--data-dir is required")
    if args.command != "audit" and args.output_dir is None:
        parser.error("--output-dir is required")
    try:
        config = load_config(args.config)
        if args.command == "publish":
            with FileLock(args.output_dir / ".training.lock", timeout=0):
                print(json.dumps(publish_run(args.output_dir, config)))
            return

        registry = training_strategies()
        dataset = load_dataset(args.data_dir)
        if args.command == "audit":
            example = dataset.train[0]
            verify_teacher_prompt(dataset, example, Path.cwd())
            print(
                json.dumps(
                    {
                        "teacher_prompt_bytes_match": True,
                        **registry.get(config.strategy).audit(config, example),
                    },
                    ensure_ascii=False,
                )
            )
            return

        state = default_runtime().git_state(Path.cwd())
        if state["dirty"]:
            raise ValueError("Training requires a clean checkout")
        sha = str(state["commit"])
        if args.command == "smoke":
            plan = run_smoke(config, dataset, sha, args.config, args.data_dir, args.output_dir)
            print(plan.selection.model_dump_json())
            return
        plan_data = None
        attention = None
        if args.command == "probe":
            batch = args.micro_batch
            if batch not in config.throughput_rule.micro_batches:
                raise ValueError("Probe requires a locked smoke microbatch")
            if args.strategy not in (config.strategy, config.throughput_rule.fallback_strategy):
                raise ValueError("Probe requires a locked training method")
            config = config.model_copy(
                update={
                    "strategy": args.strategy,
                    "micro_batch": batch,
                    "gradient_accumulation": 32 // batch,
                }
            )
        else:
            if args.smoke_plan is None:
                parser.error("train requires --smoke-plan from the completed sweep")
            config, dataset, plan = resolve_plan(args.smoke_plan, config, dataset, sha)
            plan_data = plan.model_dump(mode="json")
            attention = plan.selection.attention_implementation
        clock = default_clock()
        policy = BlackoutPolicy(load_host_registry())
        stopped = Event()
        signal.signal(signal.SIGINT, lambda *_: stopped.set())
        signal.signal(signal.SIGTERM, lambda *_: stopped.set())

        def should_pause() -> bool:
            return stopped.is_set() or policy.should_stop(config.host, clock.now())

        args.output_dir.mkdir(parents=True, exist_ok=True)
        with FileLock(args.output_dir / ".training.lock", timeout=0):
            report = TrainingJob(
                registry.get(config.strategy), LocalRunStore(args.output_dir), clock
            ).run(
                config,
                dataset,
                args.output_dir,
                sha,
                args.command == "probe",
                should_pause,
                plan_data,
                attention,
            )
        logger.info("Training status: %s", report["status"])
    except TrialOOM as exc:
        parser.exit(OOM_EXIT if args.command == "probe" else 1, f"C-ft failed: {exc}\n")
    except (
        OSError,
        ValueError,
        KeyError,
        StopIteration,
        RuntimeError,
        Timeout,
        subprocess.CalledProcessError,
        yaml.YAMLError,
    ) as exc:
        parser.exit(1, f"C-ft failed: {exc}\n")


if __name__ == "__main__":
    main()
