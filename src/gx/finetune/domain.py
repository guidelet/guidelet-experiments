import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import Field, PositiveFloat, PositiveInt, model_validator

from gx.hintdata.sampling.ids import codeforces_id
from gx.validation import StrictModel

Level = Literal["diagnosis", "L1", "L2", "L3", "L4"]
StrategyName = Literal["transformers_bf16_lora", "transformers_qlora"]
ModelFamily = Literal["qwen3_5", "gemma4", "llama3"]
QWEN3_5_LINEAR_ATTN_TARGETS = frozenset(
    {"in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"}
)


class ThroughputRule(StrictModel):
    micro_batches: list[PositiveInt]
    max_reserved_gib: PositiveInt
    max_hours: PositiveFloat
    fallback_on_slow: bool = True
    subset_seed: int
    fallback_strategy: Literal["transformers_qlora"]
    attention_candidates: list[Literal["flash_attention_2", "sdpa"]]
    attention_max_error: float = Field(gt=0, le=0.01)

    @model_validator(mode="after")
    def validate_candidates(self) -> Self:
        if self.micro_batches not in ([4, 2, 1], [1]):
            raise ValueError("Expected smoke microbatches [4, 2, 1] or [1]")
        if self.attention_candidates != ["flash_attention_2", "sdpa"]:
            raise ValueError("Expected ordered attention candidates [flash_attention_2, sdpa]")
        return self


class TrainingConfig(StrictModel):
    strategy: StrategyName
    model_family: ModelFamily = "gemma4"
    model_id: str = Field(min_length=1)
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    snapshot: Path
    host: str
    qlora_quantization: Literal["nf4"]
    qlora_double_quant: Literal[True]
    compute_dtype: Literal["bf16"]
    lora_rank: PositiveInt
    lora_alpha: PositiveInt
    lora_dropout: float = Field(ge=0, lt=1)
    attention_targets: list[str]
    mlp_targets: list[str]
    linear_attn_targets: list[str] = Field(default_factory=list)
    optimizer: Literal["paged_adamw_8bit"]
    learning_rate: float = Field(gt=0)
    scheduler: Literal["cosine"]
    warmup_ratio: float = Field(ge=0, lt=1)
    weight_decay: float = Field(ge=0)
    max_grad_norm: float = Field(gt=0)
    micro_batch: PositiveInt
    gradient_accumulation: PositiveInt
    epochs: PositiveInt
    max_seq_len: PositiveInt
    packing: Literal[False]
    overflow_policy: Literal["drop"]
    enable_thinking: Literal[False] | None = False
    seed: int
    gradient_checkpointing: Literal[True]
    group_by_length: Literal[True]
    save_steps: PositiveInt
    recent_checkpoints: PositiveInt
    logging_steps: PositiveInt
    smoke_steps: PositiveInt
    throughput_rule: ThroughputRule
    publish_repo: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")

    @model_validator(mode="after")
    def validate_recipe(self) -> Self:
        if self.micro_batch * self.gradient_accumulation != 32:
            raise ValueError("C-ft requires effective batch 32")
        if self.snapshot.name != self.revision or not self.snapshot.as_posix().startswith("/"):
            raise ValueError("snapshot must be an absolute path ending in the pinned revision")
        if set(self.attention_targets) != {"q_proj", "k_proj", "v_proj", "o_proj"}:
            raise ValueError("Expected standard attention projection names")
        if set(self.mlp_targets) != {"gate_proj", "up_proj", "down_proj"}:
            raise ValueError("Expected standard MLP projection names")
        if self.linear_attn_targets:
            if self.model_family != "qwen3_5":
                raise ValueError("linear_attn_targets is only valid for model_family='qwen3_5'")
            if len(self.linear_attn_targets) != len(set(self.linear_attn_targets)):
                raise ValueError("Duplicate entries in linear_attn_targets")
            unknown = set(self.linear_attn_targets) - QWEN3_5_LINEAR_ATTN_TARGETS
            if unknown:
                raise ValueError(f"Unsupported qwen3_5 linear_attn_targets: {sorted(unknown)}")
        if self.model_family in ("qwen3_5", "gemma4") and self.enable_thinking is not False:
            raise ValueError("qwen3_5 and gemma4 require enable_thinking=false")
        return self


def load_config(path: Path) -> TrainingConfig:
    return TrainingConfig.model_validate_json(
        json.dumps(yaml.safe_load(path.read_bytes())), strict=True
    )


class Provenance(StrictModel):
    model_id: str = Field(min_length=1)
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    prompt_version: str = Field(min_length=1)


class Message(StrictModel):
    role: Literal["system", "user", "assistant"]
    content: str


class Example(StrictModel):
    item_id: str
    sample_id: str
    problem_id: str
    batch: int
    level: Level
    messages: list[Message]

    @model_validator(mode="after")
    def validate_roles(self) -> Self:
        if [msg.role for msg in self.messages] != ["system", "user", "assistant"]:
            raise ValueError("Expected one system, user, and assistant turn")
        if not self.messages[-1].content.strip():
            raise ValueError("Empty assistant completion")
        return self


@dataclass(frozen=True)
class Dataset:
    train: list[Example]
    val: list[Example]
    sha256: dict[str, str]
    judge: Provenance
    source_manifest: dict[str, object]

    def counts(self) -> dict[str, dict[Level, int]]:
        return {
            name: dict(Counter(row.level for row in rows))
            for name, rows in (("train", self.train), ("val", self.val))
        }


class ManifestLink(StrictModel, extra="ignore"):
    path: str
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")

    def verify(self) -> str:
        raw = Path(self.path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.sha256:
            raise ValueError(f"Linked manifest checksum mismatch: {self.path}")
        return raw.decode("utf-8")


class ExcludedSplit(StrictModel, extra="ignore"):
    output: ManifestLink
    dev_overlap: Literal[0]
    eval_hint_overlap: Literal[0]


class ExclusionManifest(StrictModel, extra="ignore"):
    dev_manifest: ManifestLink
    source_sft_manifest: ManifestLink
    source_judge_unchanged: Literal[True]
    splits: dict[Literal["train", "val"], ExcludedSplit]


def load_dataset(root: Path) -> Dataset:
    hashes: dict[str, str] = {}
    manifest_file = (root / "sft_manifest.json").read_bytes()
    hashes["sft_manifest.json"] = hashlib.sha256(manifest_file).hexdigest()
    manifest = json.loads(manifest_file)
    outputs = manifest.get("outputs")
    excluded: set[str] = set()
    if "dev_manifest" in manifest:
        filter_manifest = ExclusionManifest.model_validate_json(manifest_file, strict=True)
        manifest = json.loads(filter_manifest.source_sft_manifest.verify())
        dev = json.loads(filter_manifest.dev_manifest.verify())
        excluded = {codeforces_id(value) for value in dev["canonical_problem_ids"]}
        if len(excluded) != 40:
            raise ValueError("Expected 40 locked dev problems")
        outputs = {
            name: split.output.model_dump() for name, split in filter_manifest.splits.items()
        }
        hashes["source_sft_manifest.json"] = filter_manifest.source_sft_manifest.sha256
        hashes["dev_manifest.json"] = filter_manifest.dev_manifest.sha256
    splits: list[list[Example]] = []
    seen: set[str] = set()
    problems: list[set[str]] = []
    for split in ("train", "val"):
        filename = f"sft_{split}.jsonl"
        data = (root / filename).read_bytes()
        checksum = hashlib.sha256(data).hexdigest()
        if checksum != outputs[split]["sha256"]:
            raise ValueError(f"SFT checksum mismatch: {filename}")
        hashes[filename] = checksum
        rows = [Example.model_validate_json(line, strict=True) for line in data.splitlines()]
        if not rows:
            raise ValueError(f"Empty SFT split: {split}")
        for row in rows:
            if row.item_id in seen:
                raise ValueError(f"Duplicate SFT item: {row.item_id}")
            seen.add(row.item_id)
        splits.append(rows)
        problems.append({codeforces_id(row.problem_id) for row in rows})
    if excluded & (problems[0] | problems[1]):
        raise ValueError("SFT retains problems from the excluded dev set")
    if problems[0] & problems[1]:
        raise ValueError("Train and validation SFT problems overlap")
    return Dataset(
        splits[0],
        splits[1],
        hashes,
        Provenance.model_validate(manifest["judge"], strict=True),
        manifest,
    )


def assistant_labels(prefix: list[int], full: list[int], max_seq_len: int) -> list[int] | None:
    if full[: len(prefix)] != prefix or len(full) <= len(prefix):
        raise ValueError("Gemma template did not preserve the assistant generation boundary")
    if len(full) > max_seq_len:
        return None
    return [-100] * len(prefix) + full[len(prefix) :]
