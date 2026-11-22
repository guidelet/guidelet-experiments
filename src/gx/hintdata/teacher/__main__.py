import argparse
import logging
import os
import signal
import subprocess
from pathlib import Path
from threading import Event

import httpx
import yaml
from filelock import FileLock, Timeout
from pydantic import HttpUrl, ValidationError

from gx.composition import default_clock, default_sleeper
from gx.hosts import BlackoutPolicy, load_host_registry

from .adapters import GemmaCounter, JsonlSink, JsonlSource, VllmClient
from .generate import SampleGeneration
from .job import TeacherJob
from .models import TeacherConfig
from .prompt import TeacherPrompts

logger = logging.getLogger(__name__)


def load_config(path: Path) -> TeacherConfig:
    return TeacherConfig.model_validate(
        yaml.safe_load(path.read_text(encoding="utf-8")), strict=True
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Generate M2-FT teacher hints")
    parser.add_argument("--config", type=Path, default=Path("configs/hintdata/teacher.yaml"))
    parser.add_argument("--base-url", type=HttpUrl, default=os.environ.get("GX_TEACHER_BASE_URL"))
    parser.add_argument("--prompts", type=Path, default=Path("prompts/m2_pilot"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--data-manifest", type=Path)
    parser.add_argument("--host", default="a6000")
    parser.add_argument("--hosts", type=Path, default=Path("configs/hosts.yaml"))
    parser.add_argument("--retry-status", choices=("server_error",))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.follow != (args.data_manifest is not None):
        parser.error("--follow requires --data-manifest for the producer's final manifest")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    try:
        config = load_config(args.config)
        if args.base_url is not None:
            config = config.model_copy(
                update={"serving": config.serving.model_copy(update={"base_url": args.base_url})}
            )
        prompts = TeacherPrompts(args.prompts, config.prompt_version)
        clock = default_clock()
        sleeper = default_sleeper()
        host = load_host_registry(args.hosts).get(args.host)
        policy = BlackoutPolicy()
        stopped = Event()

        def paused() -> bool:
            return stopped.is_set() or policy.should_stop(host, clock.now())

        if paused():
            raise RuntimeError("Host is in or approaching its blackout window")
        signal.signal(signal.SIGTERM, lambda *_: stopped.set())
        signal.signal(signal.SIGINT, lambda *_: stopped.set())
        if not args.follow and not args.input.is_file():
            raise FileNotFoundError(args.input)
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        counter = GemmaCounter(config)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        token = os.environ.get("GX_TEACHER_API_KEY")
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        with (
            FileLock(args.output_dir / ".teacher.lock", timeout=0),
            httpx.Client(
                headers=headers,
                timeout=config.serving.timeout_seconds,
                trust_env=False,
            ) as client,
        ):
            llm = VllmClient(config, client, sleeper, paused)
            generator = SampleGeneration(config, prompts, llm, counter, clock)
            job = TeacherJob(
                config,
                generator,
                JsonlSource(args.input, args.data_manifest),
                JsonlSink(args.output_dir),
                clock,
                sleeper,
                paused,
                sha,
            )
            status = job.run(retry_server_errors=args.retry_status is not None, limit=args.limit)
            logger.info("Teacher job status: %s", status)
    except (
        OSError,
        RuntimeError,
        ValidationError,
        ValueError,
        TypeError,
        KeyError,
        Timeout,
        yaml.YAMLError,
    ) as exc:
        parser.exit(1, f"Teacher job failed: {exc}\n")


if __name__ == "__main__":
    main()
