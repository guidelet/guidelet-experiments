import argparse
import json
import logging
import signal
from pathlib import Path
from threading import Event

import yaml
from filelock import FileLock, Timeout

from gx.composition import default_clock, default_runtime
from gx.hosts import BlackoutPolicy, load_host_registry
from gx.registry import Registry

from .adapter import TransformersQLoRA
from .audit import verify_teacher_prompt
from .domain import load_config, load_dataset
from .job import TrainingJob, TrainingStrategy
from .publish import publish_run
from .storage import LocalRunStore

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Train and resume the pinned M2 C-ft adapter")
    parser.add_argument("command", choices=("audit", "smoke", "train", "publish"))
    parser.add_argument("--config", type=Path, default=Path("configs/finetune/qlora-c-ft.yaml"))
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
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

        registry: Registry[TrainingStrategy] = Registry()
        registry.register("transformers_qlora", TransformersQLoRA())
        strategy = registry.get(config.strategy)
        dataset = load_dataset(args.data_dir)
        if args.command == "audit":
            example = dataset.train[0]
            verify_teacher_prompt(dataset, example, Path.cwd())
            print(
                json.dumps(
                    {"teacher_prompt_bytes_match": True, **strategy.audit(config, example)},
                    ensure_ascii=False,
                )
            )
            return

        state = default_runtime().git_state(Path.cwd())
        if state["dirty"]:
            raise ValueError("Training requires a clean checkout")
        clock = default_clock()
        policy = BlackoutPolicy(load_host_registry())
        stopped = Event()
        signal.signal(signal.SIGINT, lambda *_: stopped.set())
        signal.signal(signal.SIGTERM, lambda *_: stopped.set())

        def should_pause() -> bool:
            return stopped.is_set() or policy.should_stop(config.host, clock.now())

        args.output_dir.mkdir(parents=True, exist_ok=True)
        with FileLock(args.output_dir / ".training.lock", timeout=0):
            report = TrainingJob(strategy, LocalRunStore(args.output_dir), clock).run(
                config,
                dataset,
                args.output_dir,
                str(state["commit"]),
                args.command == "smoke",
                should_pause,
            )
        logger.info("Training status: %s", report["status"])
    except (
        OSError,
        ValueError,
        KeyError,
        StopIteration,
        RuntimeError,
        Timeout,
        yaml.YAMLError,
    ) as exc:
        parser.exit(1, f"C-ft failed: {exc}\n")


if __name__ == "__main__":
    main()
