from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from pydantic import ValidationError

from gx.finetune.adapter import (
    GEMMA_TURN_START,
    LLAMA3_ASSISTANT_START,
    LLAMA3_TURN_END,
    NO_THINK,
    QWEN_ASSISTANT_START,
    QWEN_NO_THINK,
    QWEN_NO_THINK_SINGLE_NL,
    QWEN_TURN_END,
    TURN_END,
    _has_weights,
    _targets,
    training_text,
)
from gx.finetune.domain import TrainingConfig, load_config, load_dataset


class FakeModel:
    def __init__(self, config: object, module_names: list[str]) -> None:
        self.config = config
        self._names = module_names

    def named_modules(self) -> list[tuple[str, object]]:
        return [(name, object()) for name in self._names]


def _qwen3_5_modules(num_layers: int) -> tuple[list[str], list[str]]:
    layer_types: list[str] = []
    names = [
        "model.visual.blocks.0.attn.qkv",
        "model.visual.blocks.0.mlp.linear_fc1",
        "mtp.layers.0.self_attn.q_proj",
        "mtp.layers.0.mlp.gate_proj",
    ]
    for i in range(num_layers):
        if (i + 1) % 4 == 0:
            layer_types.append("full_attention")
            for p in ("q_proj", "k_proj", "v_proj", "o_proj"):
                names.append(f"model.language_model.layers.{i}.self_attn.{p}")
        else:
            layer_types.append("linear_attention")
            for p in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"):
                names.append(f"model.language_model.layers.{i}.linear_attn.{p}")
        for p in ("gate_proj", "up_proj", "down_proj"):
            names.append(f"model.language_model.layers.{i}.mlp.{p}")
    return layer_types, names


@pytest.mark.parametrize(("num_layers", "expected_full", "expected_lin"), [(32, 8, 24), (64, 16, 48)])
def test_qwen3_5_targets_and_templates_for_9b_and_27b(
    num_layers: int, expected_full: int, expected_lin: int
) -> None:
    config = load_config(Path("configs/finetune/qwen3.5-9b-lora.yaml"))
    assert config.model_family == "qwen3_5"
    layer_types, names = _qwen3_5_modules(num_layers)
    model = FakeModel(SimpleNamespace(text_config=SimpleNamespace(layer_types=layer_types)), names)
    matched = _targets(model, config)
    assert all(not name.startswith(("model.visual.", "mtp.")) for name in matched)
    assert len(matched) == expected_full * 4 + num_layers * 3 + expected_lin * 5

    # Without linear_attn_targets: still matches self_attn + mlp cleanly
    no_lin = config.model_copy(update={"linear_attn_targets": []})
    matched_no_lin = _targets(model, no_lin)
    assert len(matched_no_lin) == expected_full * 4 + num_layers * 3

    # Template boundary with empty think block (both double-newline and single-newline)
    header = "<|im_start|>system\nSys<|im_end|>\n<|im_start|>user\nU<|im_end|>\n"
    for suffix in (QWEN_NO_THINK, QWEN_NO_THINK_SINGLE_NL):
        prefix = header + QWEN_ASSISTANT_START + suffix
        full = prefix + '{"hint":"x"}' + QWEN_TURN_END + "\n"
        assert training_text(prefix, full, "qwen3_5") == prefix + '{"hint":"x"}' + QWEN_TURN_END
    # Reject malformed prefixes strictly
    bad_prefix = header + QWEN_ASSISTANT_START + "<think>\nreasoning\n</think>\n\n"
    with pytest.raises(ValueError, match="Unexpected Qwen3.5 non-thinking chat template prefix"):
        training_text(bad_prefix, bad_prefix + "hi" + QWEN_TURN_END, "qwen3_5")


def test_gemma4_e4b_and_12b_templates_and_targets() -> None:
    cfg_e4b = load_config(Path("configs/finetune/gemma4-e4b-lora.yaml"))
    assert cfg_e4b.model_family == "gemma4"
    assert cfg_e4b.strategy == "transformers_bf16_lora"
    assert cfg_e4b.throughput_rule.fallback_strategy == "transformers_qlora"
    assert cfg_e4b.epochs == 1
    assert cfg_e4b.lora_rank == 16
    assert cfg_e4b.lora_alpha == 32
    assert cfg_e4b.lora_dropout == 0.05
    assert cfg_e4b.learning_rate == 0.0002
    assert cfg_e4b.warmup_ratio == 0.03
    assert cfg_e4b.seed == 42
    assert cfg_e4b.micro_batch * cfg_e4b.gradient_accumulation == 32
    assert cfg_e4b.max_seq_len == 6144
    # E4B prefix ends with <|turn>model\n (no empty thought channel)
    header = "<bos><|turn>system\nSys<turn|>\n<|turn>user\nU<turn|>\n"
    prefix_e4b = header + GEMMA_TURN_START
    full_e4b = prefix_e4b + '{"hint":"x"}' + TURN_END + "\n"
    assert training_text(prefix_e4b, full_e4b, "gemma4") == prefix_e4b + '{"hint":"x"}' + TURN_END
    # 12B prefix ends with NO_THINK
    prefix_12b = prefix_e4b + NO_THINK
    assert training_text(prefix_12b, full_e4b, "gemma4") == prefix_12b + '{"hint":"x"}' + TURN_END

    # Target counts for E4B (42 layers, 18 kv-shared -> either 24 or 42 v_proj; audio/vision ignored)
    names = [
        "model.audio_tower.layers.0.self_attn.q_proj",
        "model.vision_tower.encoder.layers.0.self_attn.q_proj",
    ]
    for i in range(42):
        for p in ("q_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
            block = (
                "mlp"
                if p.endswith("_proj") and p in ("gate_proj", "up_proj", "down_proj")
                else "self_attn"
            )
            names.append(f"model.language_model.layers.{i}.{block}.{p}")
        if i < 24:
            names.append(f"model.language_model.layers.{i}.self_attn.v_proj")
    model = FakeModel(
        SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=42, num_kv_shared_layers=18)),
        names,
    )
    matched = _targets(model, cfg_e4b)
    assert all(name.startswith("model.language_model.") for name in matched)
    assert len(matched) == 42 * 6 + 24

    # Full 42 v_proj layout (observed in google/gemma-4-E4B-it@4ecc2ba6 safetensors)
    full_v_names = [*names, *(f"model.language_model.layers.{i}.self_attn.v_proj" for i in range(24, 42))]
    model_full_v = FakeModel(
        SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=42, num_kv_shared_layers=18)),
        full_v_names,
    )
    matched_full_v = _targets(model_full_v, cfg_e4b)
    assert all(name.startswith("model.language_model.") for name in matched_full_v)
    assert len(matched_full_v) == 42 * 7


    # Real Gemma-4-E4B KV-shared layout (42 layers, 18 kv-shared -> 24 k_proj and 24 v_proj)
    kv_shared_names = [n for n in names if not (n.endswith(".k_proj") and int(n.split(".")[3]) >= 24)]
    model_kv_shared = FakeModel(
        SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=42, num_kv_shared_layers=18)),
        kv_shared_names,
    )
    matched_kv_shared = _targets(model_kv_shared, cfg_e4b)
    assert all(name.startswith("model.language_model.") for name in matched_kv_shared)
    assert len(matched_kv_shared) == 42 * 5 + 24 * 2


def test_llama3_config_targets_and_template() -> None:
    cfg = load_config(Path("configs/finetune/llama3.1-8b-lora.yaml"))
    assert cfg.model_family == "llama3"
    names = [
        f"model.layers.{i}.{block}.{proj}"
        for i in range(32)
        for block, projs in (
            ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
            ("mlp", ("gate_proj", "up_proj", "down_proj")),
        )
        for proj in projs
    ]
    model = FakeModel(SimpleNamespace(num_hidden_layers=32), names)
    assert len(_targets(model, cfg)) == 32 * 7

    header = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>"
    prefix = header + LLAMA3_ASSISTANT_START
    full = prefix + '{"hint":"x"}' + LLAMA3_TURN_END
    assert training_text(prefix, full, "llama3") == full


def test_validation_guards_and_sharded_weights(tmp_path: Path) -> None:
    raw = yaml.safe_load(Path("configs/finetune/llama3.1-8b-lora.yaml").read_bytes())
    raw["linear_attn_targets"] = ["in_proj_qkv"]
    with pytest.raises(ValidationError, match="linear_attn_targets"):
        TrainingConfig.model_validate(raw)

    raw_qwen = yaml.safe_load(Path("configs/finetune/qwen3.5-9b-lora.yaml").read_bytes())
    raw_qwen["linear_attn_targets"] = ["bogus_proj"]
    with pytest.raises(ValidationError, match="Unsupported qwen3_5"):
        TrainingConfig.model_validate(raw_qwen)

    assert not _has_weights(tmp_path)
    (tmp_path / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
    assert _has_weights(tmp_path)


def test_load_dataset_chained_sft_crlf_clean_v2_manifest(tmp_path: Path) -> None:
    import hashlib
    import json

    def _sha(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    dev_path = tmp_path / "dev_manifest.json"
    dev_path.write_text(
        json.dumps({"canonical_problem_ids": [f"{i}/A" for i in range(1, 41)]}),
        encoding="utf-8",
    )
    base_manifest = tmp_path / "base_sft_manifest.json"
    base_manifest.write_text(
        json.dumps(
            {
                "judge": {
                    "model_id": "gpt-oss:120b",
                    "revision": "a" * 40,
                    "prompt_version": "m2-judge-lak-v1",
                }
            }
        ),
        encoding="utf-8",
    )
    v0_manifest = tmp_path / "v0_sft_manifest.json"
    v0_manifest.write_text(
        json.dumps(
            {
                "dev_manifest": {"path": str(dev_path), "sha256": _sha(dev_path)},
                "source_sft_manifest": {"path": str(base_manifest), "sha256": _sha(base_manifest)},
                "source_judge_unchanged": True,
                "splits": {
                    "train": {
                        "output": {"path": "x", "sha256": "0" * 64},
                        "dev_overlap": 0,
                        "eval_hint_overlap": 0,
                    },
                    "val": {
                        "output": {"path": "y", "sha256": "0" * 64},
                        "dev_overlap": 0,
                        "eval_hint_overlap": 0,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    v1_manifest = tmp_path / "v1_sft_manifest.json"
    v1_manifest.write_text(
        json.dumps(
            {
                "dev_manifest": {"path": str(dev_path), "sha256": _sha(dev_path)},
                "source_sft_manifest": {"path": str(v0_manifest), "sha256": _sha(v0_manifest)},
                "source_data_unchanged": True,
                "splits": {
                    "train": {
                        "output": {"path": "x", "sha256": "0" * 64},
                        "dev_overlap": 0,
                        "eval_hint_overlap": 0,
                    },
                    "val": {
                        "output": {"path": "y", "sha256": "0" * 64},
                        "dev_overlap": 0,
                        "eval_hint_overlap": 0,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    v2_dir = tmp_path / "sft-crlf-clean-v2"
    v2_dir.mkdir()
    train_row = {
        "item_id": "t1",
        "sample_id": "s1",
        "problem_id": "101/A",
        "batch": 1,
        "level": "L2",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "usr"},
            {"role": "assistant", "content": "hint"},
        ],
    }
    val_row = {**train_row, "item_id": "v1", "sample_id": "s2", "problem_id": "102/A"}
    train_path = v2_dir / "sft_train.jsonl"
    val_path = v2_dir / "sft_val.jsonl"
    train_path.write_text(json.dumps(train_row) + "\n", encoding="utf-8")
    val_path.write_text(json.dumps(val_row) + "\n", encoding="utf-8")

    (v2_dir / "sft_manifest.json").write_text(
        json.dumps(
            {
                "dataset_name": "sft-crlf-clean-v2",
                "source_v1_manifest": {"path": str(v1_manifest), "sha256": _sha(v1_manifest)},
                "source_data_unchanged": True,
                "splits": {
                    "train": {
                        "output": {"path": str(train_path), "sha256": _sha(train_path)},
                        "dev_overlap": 0,
                        "eval_hint_overlap": 0,
                    },
                    "val": {
                        "output": {"path": str(val_path), "sha256": _sha(val_path)},
                        "dev_overlap": 0,
                        "eval_hint_overlap": 0,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    ds = load_dataset(v2_dir)
    assert len(ds.train) == 1 and len(ds.val) == 1
    assert ds.judge.model_id == "gpt-oss:120b"
    assert ds.sha256["sft_train.jsonl"] == _sha(train_path)
    assert ds.sha256["sft_val.jsonl"] == _sha(val_path)
    assert ds.sha256["dev_manifest.json"] == _sha(dev_path)


def test_sealion_27b_qlora_config() -> None:
    cfg = load_config(Path("configs/finetune/sealion-27b-qlora.yaml"))
    assert cfg.strategy == "transformers_qlora"
    assert cfg.model_family == "qwen3_5"
    assert cfg.model_id == "aisingapore/Qwen-SEA-LION-v4.5-27B-IT"
    assert cfg.revision == "544e416f68a5700c7577547ad48e351e7d294116"
    assert cfg.epochs == 1
    assert cfg.lora_rank == 16
    assert cfg.lora_alpha == 32
    assert cfg.micro_batch == 1
    assert cfg.gradient_accumulation == 32
    assert cfg.max_seq_len == 6144
    assert cfg.recent_checkpoints == 1
    layer_types, names = _qwen3_5_modules(64)
    model = FakeModel(SimpleNamespace(text_config=SimpleNamespace(layer_types=layer_types)), names)
    matched = _targets(model, cfg)
    assert len(matched) == 16 * 4 + 64 * 3 + 48 * 5

