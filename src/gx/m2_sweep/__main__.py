import argparse
import json
import logging
import os
import signal
import subprocess
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from threading import Event

import httpx
import yaml
from filelock import FileLock, Timeout
from pydantic import Field

from gx.baseline.types import Problem
from gx.composition import default_clock, default_runtime
from gx.hintdata.sampling.ids import codeforces_id
from gx.hintdata.sft.lingua import Lingua
from gx.hintdata.sft.rules import HintFilter
from gx.hintdata.teacher.adapters import atomic_write
from gx.hosts import BlackoutPolicy, load_host_registry
from gx.modules.m2_pilot.prompts import ProblemEvidence, load_prompt_templates
from gx.validation import StrictModel

from .adapters import ServingConfig, SystemdVllm
from .grading import judge_items, prefilter
from .plan import Candidates, SweepConfig, schedule
from .runner import Example, JsonlResults, Result, SweepRunner

logger = logging.getLogger(__name__)


class DevItem(StrictModel):
    problem: Problem
    evidence: ProblemEvidence


class DevManifest(StrictModel):
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    problem_ids: list[str]


def load_dev(path: Path, manifest: DevManifest) -> dict[str, Example]:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != manifest.sha256:
        raise ValueError("Sweep input SHA256 differs from dev manifest")
    examples: dict[str, Example] = {}
    for line in raw.splitlines():
        row = DevItem.model_validate_json(line, strict=True)
        key = codeforces_id(row.problem.id)
        if (
            key in examples
            or key != codeforces_id(row.evidence.problem_id)
            or row.evidence.mismatch
            or not row.problem.accepted_code
            or not row.problem.incorrect_code
        ):
            raise ValueError(f"Invalid or duplicate dev evidence for {key}")
        examples[key] = Example(row.problem, row.evidence)
    if set(examples) != {codeforces_id(value) for value in manifest.problem_ids}:
        raise ValueError("Dev manifest and examples have different problem IDs")
    return examples


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Generate or prepare LAK grading for the M2 sweep")
    parser.add_argument("phase", choices=("validate", "generate", "prepare-grading"))
    parser.add_argument("--candidates", type=Path, default=Path("configs/m2-sweep/candidates.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/m2-sweep/configs.yaml"))
    parser.add_argument("--serving-config", type=Path)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--dev-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--smoke-model")
    args = parser.parse_args()
    try:
        models = Candidates.model_validate(
            yaml.safe_load(args.candidates.read_bytes()),
            strict=True,
        )
        config = SweepConfig.model_validate(yaml.safe_load(args.config.read_bytes()), strict=True)
        manifest = DevManifest.model_validate_json(args.dev_manifest.read_bytes(), strict=True)
        inputs = load_dev(args.dev, manifest)
        units = list(schedule(models, config, manifest.problem_ids))
        if args.smoke_model:
            models.registry().get(args.smoke_model)
            smoke_ids = {codeforces_id(value) for value in manifest.problem_ids[:3]}
            units = [
                unit
                for unit in units
                if unit.model_id == args.smoke_model
                and unit.problem_id in smoke_ids
                and unit.seed == config.primary_seed
            ]
        templates = load_prompt_templates(Path("prompts/m2_pilot"), config.prompt_version)
        if args.phase == "validate":
            logger.info("Validated %d sweep items", len(units))
            return
        state = default_runtime().git_state(Path.cwd())
        if state["dirty"]:
            raise ValueError("Sweep requires a clean checkout")
        identity: dict[str, object] = {
            "git_sha": state["commit"],
            "dataset_sha256": manifest.sha256,
            "dev_problem_ids": manifest.problem_ids,
            "candidates": models.model_dump(mode="json"),
            "config": config.model_dump(mode="json"),
            "prompt_sha256": sha256(
                json.dumps(asdict(templates), sort_keys=True).encode(),
            ).hexdigest(),
            "smoke_model": args.smoke_model,
        }
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with FileLock(args.output_dir / ".generation.lock", timeout=0):
            if args.phase == "generate":
                if not args.serving_config:
                    raise ValueError("Generation requires --serving-config")
                serving = ServingConfig.model_validate(
                    yaml.safe_load(args.serving_config.read_bytes()),
                    strict=True,
                )
                identity["serving"] = serving.model_dump(mode="json")
                token = os.environ["VLLM_API_KEY"]
                if not token:
                    raise ValueError("Set VLLM_API_KEY before starting vLLM")
                clock = default_clock()
                policy = BlackoutPolicy(load_host_registry())
                stop = Event()
                signal.signal(signal.SIGTERM, lambda *_: stop.set())
                signal.signal(signal.SIGINT, lambda *_: stop.set())
                runner = SweepRunner(SystemdVllm(serving, token), templates, clock)
                runner.run(
                    models.registry(),
                    config,
                    units,
                    inputs,
                    JsonlResults(args.output_dir),
                    json.dumps(identity, sort_keys=True),
                    lambda: stop.is_set() or policy.should_stop("a6000", clock.now()),
                )
                return
            stored = json.loads((args.output_dir / "generation_lineage.json").read_bytes())
            if any(stored.get(key) != value for key, value in identity.items()):
                raise ValueError("Grading requires the same generation lineage")
            rows = [
                Result.model_validate_json(line, strict=True)
                for line in (args.output_dir / "generated.jsonl").read_bytes().splitlines()
            ]
            expected = {(u.model_id, u.condition, u.problem_id, u.seed) for u in units}
            if len(rows) != len(expected) or {row.key() for row in rows} != expected:
                raise ValueError("Finish generation before preparing grading")
            gates = prefilter(
                rows, inputs, HintFilter(config.language_and_code_rules, Lingua()), config
            )
            atomic_write(
                args.output_dir / "judge_input.jsonl",
                (item.model_dump_json() + "\n" for item in judge_items(rows, inputs, gates)),
            )
            atomic_write(
                args.output_dir / "generation_gates.json",
                (
                    json.dumps(
                        [
                            {
                                "model_id": model,
                                "condition": condition,
                                "seed": seed,
                                **asdict(result),
                            }
                            for (model, condition, seed), result in gates.items()
                        ],
                        indent=2,
                    ),
                    "\n",
                ),
            )
    except (
        OSError,
        KeyError,
        ValueError,
        RuntimeError,
        Timeout,
        yaml.YAMLError,
        subprocess.CalledProcessError,
        httpx.HTTPError,
    ) as exc:
        parser.exit(1, f"M2 sweep failed: {exc}\n")


if __name__ == "__main__":
    main()
