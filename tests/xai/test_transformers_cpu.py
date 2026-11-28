"""Optional offline tests with tiny random Transformers models and real LoRA."""

from importlib import import_module
from math import isfinite
from pathlib import Path

import pytest

from gx.adapters.xai_hf import TransformersRuntime
from gx.xai.config import ModelConfig

_CHAT = (
    "{% for message in messages %}{{ message.role + ' ' + message.content + ' ' }}"
    "{% endfor %}{% if add_generation_prompt %}assistant "
    "{% if enable_thinking is defined and not enable_thinking %}silent {% endif %}{% endif %}"
)


@pytest.mark.parametrize(
    ("configuration", "architecture"),
    [
        ("Qwen3Config", "Qwen3ForCausalLM"),
        ("Qwen3_5Config", "Qwen3_5ForConditionalGeneration"),
        ("LlamaConfig", "LlamaForCausalLM"),
        ("Qwen2Config", "Qwen2ForCausalLM"),
        ("Gemma4UnifiedConfig", "Gemma4UnifiedForConditionalGeneration"),
    ],
    ids=["qwen3", "qwen3_5-conditional", "llama3", "sailor2-qwen2", "gemma4-unified"],
)
def test_transformers_cpu_grad_input(tmp_path: Path, configuration: str, architecture: str) -> None:
    """Load tiny local weights, verify native chat rendering, causal parity, and gradients."""
    torch = pytest.importorskip("torch")
    hf = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    tokenizers = import_module("tokenizers")
    torch.manual_seed(42)
    shape = {
        "vocab_size": 32,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
    }
    if configuration == "Qwen3_5Config":
        model_config = hf.Qwen3_5Config(
            text_config={
                **shape,
                "num_hidden_layers": 2,
                "layer_types": ["linear_attention", "full_attention"],
                "linear_key_head_dim": 8,
                "linear_value_head_dim": 8,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
            },
            vision_config={
                "depth": 1,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_heads": 4,
                "out_hidden_size": 32,
                "num_position_embeddings": 16,
            },
            image_token_id=14,
            video_token_id=15,
        )
    elif configuration == "Gemma4UnifiedConfig":
        model_config = hf.Gemma4UnifiedConfig(
            text_config={**shape, "layer_types": ["sliding_attention"]},
        )
    else:
        model_config = getattr(hf, configuration)(**shape)
    model = getattr(hf, architecture)(model_config)
    base = tmp_path / "base"
    model.save_pretrained(base)
    vocabulary = {
        word: index
        for index, word in enumerate(
            ("[UNK]", "[BOS]", "[EOS]", "system", "user", "assistant", "silent", "prompt", "x")
        )
    }
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocabulary, unk_token="[UNK]"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tokenizer = hf.PreTrainedTokenizerFast(tokenizer_object=tok, chat_template=_CHAT)
    if configuration == "Qwen2Config":
        # Qwen2 uses a native ByteLevel BPE tokenizer, rather than WordLevel.
        characters = sorted(set("user prompt assistant silent ".replace(" ", "Ġ")))
        tokenizer = hf.Qwen2Tokenizer(
            vocab={"<|endoftext|>": 0, **{ch: i for i, ch in enumerate(characters, 1)}},
            chat_template=_CHAT,
        )
    tokenizer.save_pretrained(base)
    adapted = peft.get_peft_model(
        model, peft.LoraConfig(task_type="CAUSAL_LM", target_modules=["q_proj"], r=2)
    )
    for name, parameter in adapted.named_parameters():
        if "lora_B" in name:
            with torch.no_grad():
                parameter.fill_(0.1)
    adapter = tmp_path / "adapter"
    adapted.save_pretrained(adapter)
    runtime = TransformersRuntime(
        ModelConfig(
            model_id=str(base),
            revision="a" * 40,
            serving_mode="transformers",
            device="cpu",
            dtype="float32",
            quantization="none",
            adapter=adapter,
            local_files_only=True,
        ),
        seed=42,
        max_context=64,
    )
    assert type(runtime.model.get_base_model()).__name__ == architecture
    prompt = runtime.render([{"role": "user", "content": "prompt"}])
    assert prompt == "user prompt assistant silent "
    prefix = runtime.encode(prompt).ids
    assert len(prefix) >= 4
    ids = (*prefix, 8, 7)
    positions = (len(prefix), len(prefix) + 1)
    full = runtime.log_probs(ids, positions)
    assert full[0] == pytest.approx(runtime.log_probs(ids[:-1], positions[:1])[0], abs=1e-5)
    assert runtime._checkpoint_layers
    calls = 0
    for layer in runtime._checkpoint_layers:
        original_fn = layer._gradient_checkpointing_func

        def wrapped(fn: object, *args: object, _orig: object = original_fn) -> object:
            nonlocal calls
            calls += 1
            return _orig(fn, *args)  # type: ignore[operator]

        layer._gradient_checkpointing_func = wrapped
    ranked = runtime.gradient(ids, positions, len(prefix))
    expected_layers = 2 if configuration == "Qwen3_5Config" else 1
    assert calls == expected_layers
    assert all(not layer.training for layer in runtime._checkpoint_layers)
    assert len(ranked) == len(prefix) and all(map(isfinite, ranked)) and any(ranked)
    calls_before_eval = calls
    assert runtime.log_probs(ids, positions) == pytest.approx(full, abs=1e-6)
    assert calls == calls_before_eval
    with runtime.model.disable_adapter():
        without_lora = runtime.gradient(ids, positions, len(prefix))
    assert ranked != pytest.approx(without_lora, abs=1e-7)
