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
    QWEN_TURN_END,
    TURN_END,
    _has_weights,
    _targets,
    training_text,
)
from gx.finetune.domain import TrainingConfig, load_config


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

    # Template boundary with empty think block
    header = "<|im_start|>system\nSys<|im_end|>\n<|im_start|>user\nU<|im_end|>\n"
    prefix = header + QWEN_ASSISTANT_START + QWEN_NO_THINK
    full = prefix + '{"hint":"x"}' + QWEN_TURN_END + "\n"
    assert training_text(prefix, full, "qwen3_5") == prefix + '{"hint":"x"}' + QWEN_TURN_END


def test_gemma4_e4b_and_12b_templates_and_targets() -> None:
    cfg_e4b = load_config(Path("configs/finetune/gemma4-e4b-lora.yaml"))
    assert cfg_e4b.model_family == "gemma4"
    # E4B prefix ends with <|turn>model\n (no empty thought channel)
    header = "<bos><|turn>system\nSys<turn|>\n<|turn>user\nU<turn|>\n"
    prefix_e4b = header + GEMMA_TURN_START
    full_e4b = prefix_e4b + '{"hint":"x"}' + TURN_END + "\n"
    assert training_text(prefix_e4b, full_e4b, "gemma4") == prefix_e4b + '{"hint":"x"}' + TURN_END
    # 12B prefix ends with NO_THINK
    prefix_12b = prefix_e4b + NO_THINK
    assert training_text(prefix_12b, full_e4b, "gemma4") == prefix_12b + '{"hint":"x"}' + TURN_END

    # Target counts for E4B (42 layers, 18 kv-shared -> 24 v_proj)
    names = []
    for i in range(42):
        for p in ("q_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
            block = "mlp" if p.endswith("_proj") and p in ("gate_proj", "up_proj", "down_proj") else "self_attn"
            names.append(f"model.language_model.layers.{i}.{block}.{p}")
        if i < 24:
            names.append(f"model.language_model.layers.{i}.self_attn.v_proj")
    model = FakeModel(
        SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=42, num_kv_shared_layers=18)),
        names,
    )
    matched = _targets(model, cfg_e4b)
    assert len(matched) == 42 * 6 + 24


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
