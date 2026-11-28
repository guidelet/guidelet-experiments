"""Command-line composition for M2 L2 attribution and offline line proposals."""

import argparse
import json
import logging
from collections import Counter
from collections.abc import Callable, Iterable
from hashlib import sha256
from importlib.metadata import version
from math import comb
from pathlib import Path
from statistics import mean

import yaml

from gx.adapters.xai_cpu import cpu_quota_percent
from gx.adapters.xai_files import (
    FileCheckpoints,
    atomic_text,
    file_sha,
    read_rows,
    revision,
    tree_sha,
    unique,
    write_csv,
    write_json,
)
from gx.adapters.xai_fixture import CpuFixture
from gx.adapters.xai_hf import TransformersRuntime
from gx.adapters.xai_prepare import PrepareConfig, SnapshotProposalConfig, prepare, snapshot_items
from gx.hintdata.teacher.prompt import TeacherPrompts
from gx.registry import Registry
from gx.xai.config import (
    BugLabel,
    Item,
    Originals,
    PrepareManifest,
    ProposalConfig,
    ProposalInputConfig,
    RunConfig,
    SmokePlan,
)
from gx.xai.lifecycle import Outcome, XaiRun
from gx.xai.ports import Runtime
from gx.xai.propose import propose
from gx.xai.report import group_summary, report

LOG = logging.getLogger(__name__)


def _fingerprint(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _items(config: ProposalInputConfig) -> dict[str, Item]:
    if file_sha(config.items) != config.items_sha256:
        raise ValueError("Evaluation input SHA256 mismatch")
    items = unique(read_rows(config.items, Item))
    if len(items) != config.expected_items:
        raise ValueError(f"Expected {config.expected_items} unique items, read {len(items)}")
    if any(not item.sample.code.strip() for item in items.values()):
        raise ValueError("Expected nonempty source code")
    return items


def _runtime(config: RunConfig) -> Runtime:
    factories = Registry[Callable[[], Runtime]]()
    factories.register("cpu_fixture", lambda: CpuFixture(config.seed))
    factories.register(
        "transformers", lambda: TransformersRuntime(config.model, config.seed, config.max_context)
    )
    return factories.get(config.model.serving_mode)()


def _run(config: RunConfig) -> None:
    items = _items(config)
    prepared = (
        PrepareManifest.model_validate_json(config.prepare_manifest.read_text(encoding="utf-8"))
        if config.prepare_manifest
        else None
    )
    retained_mismatches = sum(
        item.sample.verdict_original != item.sample.verdict_regraded for item in items.values()
    )
    if prepared is not None and (
        prepared.items_sha256 != config.items_sha256
        or prepared.count != config.expected_items
        or bool(set(prepared.excluded_ac) & set(items))
        or prepared.verdict_mismatches < retained_mismatches
    ):
        raise ValueError("Prepare manifest does not match evaluation items")
    originals = unique(read_rows(config.original_hints, Originals)) if config.original_hints else {}
    if config.original_hints and set(originals) != set(items):
        raise ValueError("Supplied original generations must cover the exact evaluation population")
    labels = unique(read_rows(config.labels, BugLabel)) if config.labels else {}
    if not set(labels) <= set(items):
        raise ValueError("Reviewed labels contain unknown item IDs")
    for item_id, label in labels.items():
        if any(line > len(items[item_id].sample.code.splitlines()) for line in label.lines):
            raise ValueError(f"Reviewed line exceeds source length for {item_id}")
    prompts = TeacherPrompts(config.prompt_root, config.prompt_version)
    commit, dirty = revision()
    if dirty and config.model.device == "cuda":
        raise ValueError("CUDA execution requires a clean source revision")
    adapter = tree_sha(config.model.adapter) if config.model.adapter else None
    hashes = {
        "items": config.items_sha256,
        "prepare_manifest": file_sha(config.prepare_manifest) if config.prepare_manifest else None,
        "original_hints": file_sha(config.original_hints) if config.original_hints else None,
        "labels": file_sha(config.labels) if config.labels else None,
        "prompt": prompts.sha256,
        "adapter": adapter,
    }
    packages: tuple[str, ...] = (
        ("numpy",)
        if config.model.serving_mode == "cpu_fixture"
        else (
            "torch",
            "transformers",
            "peft",
            "accelerate",
        )
    )
    if config.model.quantization == "nf4":
        packages += ("bitsandbytes",)
    versions = {package: version(package) for package in packages}
    runtime_fingerprint = _fingerprint(
        {
            "model": config.model.model_dump(mode="json", exclude={"adapter", "local_files_only"}),
            "adapter_sha256": adapter,
            "prompt_sha256": prompts.sha256,
            "runtime_versions": versions,
            "seed": config.seed,
            "max_new_tokens": config.max_new_tokens,
        }
    )
    fingerprint = _fingerprint(
        {
            "git_sha": commit,
            "runtime_sha256": runtime_fingerprint,
            "hashes": hashes,
            "config": config.model_dump(
                mode="json",
                exclude={
                    "output",
                    "smoke_manifest",
                    "prepare_manifest",
                    "mode",
                    "labels",
                    "original_hints",
                    "items",
                    "prompt_root",
                    "proposal",
                },
            ),
        }
    )
    plan = (
        SmokePlan.model_validate_json(config.smoke_manifest.read_text(encoding="utf-8"))
        if config.smoke_manifest
        else None
    )
    if plan and (plan.fingerprint != fingerprint or plan.group_hours > config.gpu_hours):
        raise ValueError("Smoke manifest mismatch or group phase exceeds GPU budget")
    store = FileCheckpoints(config.output)
    with store.lock():
        store.bind(_fingerprint([fingerprint, config.mode]))
        write_json(config.output / "resolved_config.json", config.model_dump(mode="json"))
        model = _runtime(config)
        item_lengths = {
            item.item_id: len(
                model.encode(model.render(prompts.build(item.sample, "diagnosis"))).ids
            )
            for item in items.values()
        }
        ordered = sorted(
            items.values(),
            key=lambda item: (item_lengths[item.item_id], item.item_id),
        )
        selected = ordered
        if config.mode == "smoke":
            selected = [ordered[0], ordered[len(ordered) // 2], ordered[-1]]
            if len({item.item_id for item in selected}) != 3:
                raise ValueError("Smoke requires three distinct length representatives")
        runner = XaiRun(
            config, store, model, prompts, fingerprint, runtime_fingerprint, item_lengths
        )
        outcome = runner.run(selected, originals, plan)
        _publish(
            config,
            items,
            labels,
            outcome,
            {
                "git_sha": commit,
                "git_dirty": dirty,
                "input_sha256": hashes,
                "runtime_sha256": runtime_fingerprint,
                "fingerprint": fingerprint,
                "adapter_sha256": adapter,
                "runtime_versions": versions,
                "excluded_ac": list(prepared.excluded_ac) if prepared else [],
                "verdict_mismatches": (
                    prepared.verdict_mismatches if prepared else retained_mismatches
                ),
                "prepare_manifest": prepared.model_dump(mode="json") if prepared else None,
                **config.model.model_dump(mode="json"),
            },
        )


def _publish(
    config: RunConfig,
    items: dict[str, Item],
    labels: dict[str, BugLabel],
    outcome: Outcome,
    provenance: dict[str, object],
) -> None:
    stats = Counter(row.status for row in outcome.groups)
    if config.mode == "smoke" and outcome.smoke is not None:
        atomic_text(config.output / "smoke_plan.json", outcome.smoke.model_dump_json(indent=2))
    write_json(config.output / "report.json", report(items, outcome, labels, config))
    write_csv(
        config.output / "groups.csv",
        group_summary(outcome.groups, config),
        (
            "method",
            "group",
            "n",
            "mean",
            "low95",
            "high95",
            "positive_mean",
            "negative_mean",
            "mean_per_token",
        ),
    )
    write_json(
        config.output / "manifest.json",
        {
            **provenance,
            "cpu_quota_percent": cpu_quota_percent(),
            "prompt_version": config.prompt_version,
            "resolved_config": config.model_dump(mode="json"),
            "groups": list(config.groups),
            "combinations_per_item": 1 << len(config.groups),
            "random_pairs_per_item": comb(len(config.groups), 2),
            "counts": {
                "available": len(items),
                "originals": len(outcome.groups),
                "group_ok": stats["ok"],
                "span_error": stats["span_error"],
                "code_ok": len(outcome.code),
                "reviewed_labels": len(labels),
            },
            "span_error_reasons": dict(
                Counter(row.error for row in outcome.groups if row.error is not None)
            ),
            "budget": outcome.smoke.model_dump(mode="json") if outcome.smoke else None,
            "code_skipped_for_budget": bool(
                config.mode == "full" and outcome.smoke and not outcome.smoke.run_code
            ),
        },
    )
    LOG.info("XAI output %s: %s", config.output, dict(stats))


def main() -> None:
    """Run attribution or propose bug lines from inputs only."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "propose", "propose-snapshot"))
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    payload = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.command == "prepare":
        prepare_config = PrepareConfig.model_validate(payload)
        prepared = prepare(prepare_config)
        LOG.info(
            "Prepared %d items (excluded_ac=%d %s, verdict_mismatches=%d) SHA256 %s manifest=%s",
            prepared.count,
            len(prepared.excluded_ac),
            list(prepared.excluded_ac),
            prepared.verdict_mismatches,
            prepared.items_sha256,
            prepare_config.manifest_path,
        )
        return
    if args.command == "propose-snapshot":
        snapshot = SnapshotProposalConfig.model_validate(payload)
        _write_proposals(snapshot_items(snapshot), snapshot.proposal, snapshot.output)
        return
    if args.command == "propose":
        # Accept the existing run YAML before the accepted model fields are filled in.
        source = ProposalInputConfig.model_validate(payload, extra="ignore")
        _write_proposals(_items(source).values(), source.proposal, source.output)
    else:
        _run(RunConfig.model_validate(payload))


def _write_proposals(items: Iterable[Item], config: ProposalConfig, output: Path) -> None:
    rows = [propose(item, config) for item in items]
    path = output / "bug_lines.proposed.jsonl"
    atomic_text(path, "\n".join(row.model_dump_json() for row in rows) + "\n")
    LOG.info(
        "XAI proposals %s: counts=%s, mean_lines=%.3f",
        path,
        dict(Counter(row.method for row in rows)),
        mean(len(row.lines) for row in rows),
    )
