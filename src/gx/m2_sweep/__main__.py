import argparse
import json
import logging
import os
import signal
import subprocess
from dataclasses import asdict
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from threading import Event

import httpx
import yaml
from filelock import FileLock, Timeout
from pydantic import Field

from gx.baseline.types import Problem, TestCase
from gx.composition import default_clock, default_runtime
from gx.hintdata.judge.models import FailingTest, Reference, Verdict
from gx.hintdata.sampling.ids import codeforces_id
from gx.hintdata.sft.lingua import Lingua
from gx.hintdata.sft.rules import HintFilter
from gx.hintdata.teacher.adapters import atomic_write
from gx.hosts import BlackoutPolicy, load_host_registry
from gx.modules.m2_pilot.prompts import ProblemEvidence, load_prompt_templates
from gx.validation import StrictModel

from .adapters import ServingConfig, SystemdVllm
from .finetune_gate import evaluate_gate
from .grading import judge_items, prefilter
from .plan import Candidates, Gates, SweepConfig, schedule
from .ranking import best_condition, grouped_scores, rank_models
from .reporting import (
    B9_RESAMPLES,
    B9_SEED,
    build_policy_report,
    build_sweep_report,
    load_ranking_policy,
)
from .runner import Example, JsonlResults, Result, SweepRunner

logger = logging.getLogger(__name__)


class DevIncorrect(StrictModel, extra="ignore"):
    code: str
    language: str
    verdict_original: str
    verdict_regraded: str


class DevItem(StrictModel, extra="ignore"):
    problem_id: str
    canonical_problem_id: str
    statement: str
    rating: int
    incorrect: DevIncorrect
    accepted_reference: Reference
    failing_test: FailingTest


class DevOutput(StrictModel, extra="ignore"):
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class DevManifest(StrictModel, extra="ignore"):
    output: DevOutput
    canonical_problem_ids: list[str]


def load_dev(path: Path, manifest: DevManifest) -> dict[str, Example]:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != manifest.output.sha256:
        raise ValueError("Sweep input SHA256 differs from dev manifest")
    examples: dict[str, Example] = {}
    for line in raw.splitlines():
        row = DevItem.model_validate_json(line, strict=True)
        key = codeforces_id(row.problem_id)
        if key in examples or key != row.canonical_problem_id or not row.incorrect.code:
            raise ValueError(f"Invalid or duplicate dev evidence for {key}")
        test = row.failing_test
        if test.expected_output is None:
            raise ValueError(f"Expected output is missing for {key}")
        example_test = TestCase(input=test.input, output=test.expected_output)
        problem = Problem.model_validate(
            {
                "id": row.problem_id,
                "contest_id": key.split("/", 1)[0],
                "contest_start": 0,
                "rating": row.rating,
                "statement": row.statement,
                "time_limit": 1.0,
                "memory_limit": 16,
                "tests": [example_test],
                "source_split": "dev-select-v1",
                "accepted_code": row.accepted_reference.code,
                "incorrect_code": row.incorrect.code,
                "language": row.incorrect.language.lower(),
                "verdict": row.incorrect.verdict_regraded.replace("RTE", "RE"),
                "failing_test": example_test,
            },
            strict=True,
        )
        evidence = ProblemEvidence(
            problem_id=row.problem_id,
            dataset_verdict=row.incorrect.verdict_original,
            rejudged_verdict=row.incorrect.verdict_regraded,
            failing_input=test.input,
            expected_output=test.expected_output,
            actual_output=test.actual_output or "",
            mismatch=row.incorrect.verdict_original != row.incorrect.verdict_regraded,
        )
        examples[key] = Example(problem, evidence, row.accepted_reference)
    if set(examples) != set(manifest.canonical_problem_ids):
        raise ValueError("Dev manifest and examples have different problem IDs")
    return examples


def read_scores(
    directory: Path,
    verdict_path: Path,
    dataset_sha256: str,
) -> tuple[list[Result], list[Verdict]]:
    lineage = json.loads((directory / "generation_lineage.json").read_bytes())
    if lineage.get("dataset_sha256") != dataset_sha256:
        raise ValueError("Scoring requires results generated from the locked dev data")
    rows = [
        Result.model_validate_json(line, strict=True)
        for line in (directory / "generated.jsonl").read_bytes().splitlines()
    ]
    verdicts = [
        Verdict.model_validate_json(line, strict=True)
        for line in verdict_path.read_bytes().splitlines()
    ]
    return rows, verdicts


def judge_key(row: Verdict) -> tuple[str, str, str, str, str | None]:
    return row.model_id, row.revision, row.serving_mode, row.prompt_version, row.reasoning_effort


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Generate or prepare LAK grading for the M2 sweep")
    parser.add_argument(
        "phase",
        choices=(
            "validate",
            "generate",
            "measure",
            "prepare-grading",
            "rank",
            "report",
            "finetune-gate",
        ),
    )
    parser.add_argument("--candidates", type=Path, default=Path("configs/m2-sweep/candidates.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/m2-sweep/configs.yaml"))
    parser.add_argument("--serving-config", type=Path)
    parser.add_argument("--dev", type=Path)
    parser.add_argument("--dev-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--smoke-model")
    parser.add_argument("--gates", type=Path, default=Path("configs/m2-sweep/gates.yaml"))
    parser.add_argument("--seed1-dir", type=Path)
    parser.add_argument("--seed1-verdicts", type=Path)
    parser.add_argument("--verdicts", type=Path)
    parser.add_argument("--extra-generated", type=Path, action="append", default=[])
    parser.add_argument("--exclude-problem", action="append", default=[])
    parser.add_argument(
        "--ranking-policy",
        type=Path,
        default=Path("configs/m2-sweep/g233-ranking-policy.yaml"),
    )
    parser.add_argument("--policy", type=Path, default=Path("configs/m2-sweep/finetune-gate.yaml"))
    parser.add_argument("--comparison", type=Path)
    parser.add_argument("--top2-smoke", type=Path)
    parser.add_argument("--hau-approved", action="store_true")
    parser.add_argument("--now", type=datetime.fromisoformat)
    args = parser.parse_args()
    try:
        if args.phase == "finetune-gate":
            if not args.comparison or not args.now:
                raise ValueError("finetune-gate requires --comparison and --now")
            print(
                json.dumps(
                    evaluate_gate(
                        args.policy, args.comparison, args.now, args.top2_smoke, args.hau_approved
                    ),
                    indent=2,
                )
            )
            return
        if not args.dev or not args.dev_manifest or not args.output_dir:
            raise ValueError("This sweep phase requires --dev, --dev-manifest, and --output-dir")
        models = Candidates.model_validate(
            yaml.safe_load(args.candidates.read_bytes()),
            strict=True,
        )
        config = SweepConfig.model_validate(yaml.safe_load(args.config.read_bytes()), strict=True)
        gates = Gates.model_validate(yaml.safe_load(args.gates.read_bytes()), strict=True)
        manifest_bytes = args.dev_manifest.read_bytes()
        if sha256(manifest_bytes).hexdigest() != config.dev_manifest_sha256:
            raise ValueError("Dev manifest hash differs from locked sweep config")
        manifest = DevManifest.model_validate_json(manifest_bytes, strict=True)
        inputs = load_dev(args.dev, manifest)
        rule = HintFilter(gates.language_and_code_rules, Lingua())
        if args.phase == "report":
            rows = [
                Result.model_validate_json(line, strict=True)
                for line in (args.output_dir / "generated.jsonl").read_bytes().splitlines()
                if line.strip()
            ]
            for extra in args.extra_generated:
                rows.extend(
                    Result.model_validate_json(line, strict=True)
                    for line in extra.read_bytes().splitlines()
                    if line.strip()
                )
            verdicts = (
                [
                    Verdict.model_validate_json(line, strict=True)
                    for line in args.verdicts.read_bytes().splitlines()
                    if line.strip()
                ]
                if args.verdicts
                else []
            )
            if args.exclude_problem:
                excluded = {codeforces_id(p) for p in args.exclude_problem}
                filtered = [row for row in rows if row.problem_id not in excluded]
                gate_report = prefilter(filtered, inputs, rule, gates)
                payload = build_sweep_report(
                    rows,
                    verdicts,
                    gate_report,
                    exclude_problems=excluded,
                    resamples=B9_RESAMPLES,
                    seed=B9_SEED,
                )
            else:
                ranking_policy = load_ranking_policy(args.ranking_policy)
                payload = build_policy_report(
                    rows,
                    verdicts,
                    inputs,
                    rule,
                    gates,
                    ranking_policy,
                    resamples=B9_RESAMPLES,
                    seed=B9_SEED,
                )
            print(json.dumps(payload, indent=2))
            return
        ranking_excluded = (
            load_ranking_policy(args.ranking_policy).canonical_excluded()
            if args.ranking_policy.is_file()
            else set()
        )
        selected = None
        seed1_scores = []
        seed1_judges: set[tuple[str, str, str, str, str | None]] = set()
        if args.seed1_dir or args.seed1_verdicts:
            if not args.seed1_dir or not args.seed1_verdicts or args.smoke_model:
                raise ValueError("Replication requires the seed-1 results and verdicts")
            rows, verdicts = read_scores(
                args.seed1_dir, args.seed1_verdicts, manifest.output.sha256
            )
            expected = {
                (u.model_id, u.condition, u.problem_id, u.seed)
                for u in schedule(models, config, manifest.canonical_problem_ids)
            }
            if len(rows) != len(expected) or {row.key() for row in rows} != expected:
                raise ValueError("Replication requires a complete seed-1 sweep")
            seed1_judges = {judge_key(row) for row in verdicts}
            if len(seed1_judges) != 1:
                raise ValueError("Seed-1 verdicts require one pinned judge configuration")
            scored_rows = [row for row in rows if row.problem_id not in ranking_excluded]
            seed1_scores = grouped_scores(
                scored_rows, verdicts, prefilter(scored_rows, inputs, rule, gates)
            )
            selected = best_condition(seed1_scores)
        units = list(schedule(models, config, manifest.canonical_problem_ids, selected))
        if args.phase == "rank":
            if selected is None or not args.verdicts:
                raise ValueError("Ranking requires both seed verdict sets")
            rows, verdicts = read_scores(args.output_dir, args.verdicts, manifest.output.sha256)
            expected = {(u.model_id, u.condition, u.problem_id, u.seed) for u in units}
            if len(rows) != len(expected) or {row.key() for row in rows} != expected:
                raise ValueError("Ranking requires a complete seed-2 sweep")
            if {judge_key(row) for row in verdicts} != seed1_judges:
                raise ValueError("Seed-2 ranking requires the same judge configuration")
            scored_rows = [row for row in rows if row.problem_id not in ranking_excluded]
            scores = grouped_scores(
                scored_rows, verdicts, prefilter(scored_rows, inputs, rule, gates)
            )
            ranking = rank_models(
                [*seed1_scores, *scores], selected, {config.primary_seed, config.replication_seed}
            )
            print(
                json.dumps(
                    {
                        "ranking_policy_excluded": sorted(ranking_excluded),
                        "selected_condition": selected,
                        "ranking": ranking,
                        "top_two": ranking[:2],
                    },
                    indent=2,
                )
            )
            return
        if args.smoke_model:
            if not models.registry().get(args.smoke_model).enabled:
                raise ValueError("Smoke model is disabled")
            smoke_ids = {codeforces_id(value) for value in manifest.canonical_problem_ids[:3]}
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
            "dataset_sha256": manifest.output.sha256,
            "dev_problem_ids": manifest.canonical_problem_ids,
            "candidates": models.model_dump(mode="json"),
            "config": config.model_dump(mode="json"),
            "prompt_sha256": sha256(
                json.dumps(asdict(templates), sort_keys=True).encode(),
            ).hexdigest(),
            "smoke_model": args.smoke_model,
            "gates": gates.model_dump(mode="json"),
            "selected_condition": selected,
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
                budget = config.smoke_max_tokens if args.smoke_model else config.max_tokens
                if budget is None:
                    raise ValueError("Lock max_tokens in YAML after inspecting smoke truncation")
                config = config.model_copy(update={"max_tokens": budget})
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
            if args.phase == "measure":
                load: dict[str, float] = {}
                for row in rows:
                    load.setdefault(row.model_id, row.load_seconds)
                calls = sum(row.total_calls for row in rows)
                truncated = sum(row.truncated_calls for row in rows)
                print(
                    json.dumps(
                        {
                            "items": len(rows),
                            "load_seconds_by_model": load,
                            "generation_seconds": sum(row.latency_seconds for row in rows),
                            "peak_vram_mib": max(row.peak_vram_mib for row in rows),
                            "calls": calls,
                            "truncated_calls": truncated,
                            "truncation_rate": truncated / calls,
                        },
                        indent=2,
                    )
                )
                return
            gate_report = prefilter(rows, inputs, rule, gates)
            atomic_write(
                args.output_dir / "judge_input.jsonl",
                (item.model_dump_json() + "\n" for item in judge_items(rows, inputs, gate_report)),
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
                            for (model, condition, seed), result in gate_report.items()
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
