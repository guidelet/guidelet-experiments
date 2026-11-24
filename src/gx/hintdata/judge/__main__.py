import argparse
import hashlib
import logging
import os
from pathlib import Path

import httpx
import yaml
from filelock import FileLock, Timeout

from gx.composition import default_clock, default_runtime, default_sleeper

from .adapters import JsonlInput, JsonlVerdicts, OllamaCloudJudge, OpenAICompatibleJudge
from .job import JudgeJob
from .models import load_config

logger = logging.getLogger(__name__)
CLIENTS = {
    "vllm": OpenAICompatibleJudge,
    "openai": OpenAICompatibleJudge,
    "ollama": OllamaCloudJudge,
}


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Grade M2 hints with a pinned LAK judge")
    parser.add_argument("--config", type=Path, default=Path("configs/hint/judge-lak.yaml"))
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    try:
        config = load_config(args.config)
        prompt = (Path("prompts/m2_judge") / f"{config.prompt_version}.txt").read_bytes()
        prompt_sha = hashlib.sha256(prompt).hexdigest()
        state = default_runtime().git_state(Path.cwd())
        if state["dirty"]:
            raise RuntimeError("Judge requires a clean checkout")
        sha = str(state["commit"])
        token = os.environ.get(config.api_key_env)
        if config.transport != "vllm" and not token:
            raise ValueError(f"Missing credentials in {config.api_key_env}")
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with (
            FileLock(args.output_dir / ".judge.lock", timeout=0),
            httpx.Client(headers=headers, timeout=config.timeout_seconds, trust_env=False) as http,
        ):
            JudgeJob(
                config,
                prompt.decode("utf-8"),
                JsonlInput(args.input),
                CLIENTS[config.transport](config, http, default_sleeper()),
                JsonlVerdicts(args.output_dir),
                default_clock(),
            ).run(sha, prompt_sha, args.limit)
        logger.info("Judge results saved in %s", args.output_dir)
    except (OSError, RuntimeError, Timeout, ValueError, yaml.YAMLError) as exc:
        parser.exit(1, f"Judge failed: {exc}\n")


if __name__ == "__main__":
    main()
