"""Optional Transformers, Torch and PEFT integration. Import them only at runtime."""

import json
import math
import os
import platform
import re
import shutil
import time
from collections import Counter
from importlib import import_module
from typing import Any

from gx.hintdata.sampling.ids import codeforces_id

from .checkpoints import checkpoint_step, is_committed, mark_checkpoint, resume_checkpoint
from .domain import Example, ModelFamily, TrainingConfig, assistant_labels
from .job import TrainingRequest, TrainingResult, TrialOOM

NO_THINK = "<|channel>thought\n<channel|>"
GEMMA_TURN_START = "<|turn>model\n"
TURN_END = "<turn|>"
QWEN_ASSISTANT_START = "<|im_start|>assistant\n"
QWEN_NO_THINK = "<think>\n\n</think>\n\n"
QWEN_NO_THINK_SINGLE_NL = "<think>\n\n</think>\n"
QWEN_TURN_END = "<|im_end|>"
LLAMA3_ASSISTANT_START = "<|start_header_id|>assistant<|end_header_id|>\n\n"
LLAMA3_TURN_END = "<|eot_id|>"


class EvaluationPaused(RuntimeError):
    """The GPU window closed during validation."""


def training_text(
    prefix: str, full: str, model_family: ModelFamily = "gemma4"
) -> str:
    """Keep the inference generation prefix byte-for-byte across model families."""
    if model_family == "qwen3_5":
        allowed_prefixes = (
            QWEN_ASSISTANT_START + QWEN_NO_THINK,
            QWEN_ASSISTANT_START + QWEN_NO_THINK_SINGLE_NL,
            QWEN_ASSISTANT_START,
        )
        if not prefix.endswith(allowed_prefixes):
            raise ValueError("Unexpected Qwen3.5 non-thinking chat template prefix")
        cleaned = full.removesuffix("\n")
        if not cleaned.endswith(QWEN_TURN_END):
            raise ValueError("Unexpected Qwen3.5 chat template closing token")
        if cleaned.startswith(prefix):
            return cleaned
        if prefix.endswith(QWEN_NO_THINK):
            header = prefix.removesuffix(QWEN_NO_THINK)
        elif prefix.endswith(QWEN_NO_THINK_SINGLE_NL):
            header = prefix.removesuffix(QWEN_NO_THINK_SINGLE_NL)
        else:
            header = prefix
        if not cleaned.startswith(header):
            raise ValueError("Qwen3.5 full chat and generation chat disagree on the prompt")
        return prefix + cleaned[len(header) :]

    if model_family == "llama3":
        if not prefix.endswith(LLAMA3_ASSISTANT_START):
            raise ValueError("Unexpected Llama 3 chat template prefix")
        if not full.startswith(prefix) or not full.endswith(LLAMA3_TURN_END):
            raise ValueError("Llama 3 full chat and generation chat disagree on the prompt")
        return full

    # gemma4: handles both Gemma-4-12B (empty thought channel in prefix) and Gemma-4-E4B
    if not full.endswith(TURN_END + "\n"):
        raise ValueError("Unexpected Gemma 4 non-thinking chat template")
    if prefix.endswith(NO_THINK):
        header = prefix.removesuffix(NO_THINK)
        if not full.startswith(header):
            raise ValueError("Gemma full chat and generation chat disagree on the prompt")
        return prefix + full[len(header) :].removesuffix("\n")
    if prefix.endswith(GEMMA_TURN_START):
        if not full.startswith(prefix):
            raise ValueError("Gemma full chat and generation chat disagree on the prompt")
        return full.removesuffix("\n")
    raise ValueError("Unexpected Gemma 4 non-thinking chat template")


def _has_weights(snapshot: Any) -> bool:
    return bool(
        (snapshot / "model.safetensors").is_file()
        or (snapshot / "model.safetensors.index.json").is_file()
    )


def _tokenizer(config: TrainingConfig) -> Any:
    if not _has_weights(config.snapshot):
        raise ValueError(f"Pinned {config.model_family} snapshot is unavailable")
    return import_module("transformers").AutoTokenizer.from_pretrained(
        str(config.snapshot), local_files_only=True
    )


def _encode(
    tokenizer: Any, example: Example, config: TrainingConfig
) -> dict[str, list[int]] | None:
    messages = [message.model_dump() for message in example.messages]
    kwargs: dict[str, object] = {"tokenize": False}
    if config.model_family in ("qwen3_5", "gemma4") and config.enable_thinking is not None:
        kwargs["enable_thinking"] = config.enable_thinking
    prefix = tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True, **kwargs)
    formatted = tokenizer.apply_chat_template(messages, add_generation_prompt=False, **kwargs)
    text = training_text(prefix, formatted, config.model_family)
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    full_ids = tokenizer.encode(text, add_special_tokens=False)
    labels = assistant_labels(prefix_ids, full_ids, config.max_seq_len)
    return None if labels is None else {"input_ids": full_ids, "labels": labels}


def _text_config(model: Any, family: ModelFamily) -> Any:
    if family == "llama3":
        return model.config
    return getattr(model.config, "text_config", model.config)


def _targets(model: Any, config: TrainingConfig) -> list[str]:
    names: list[str] = []
    counts: dict[str, int] = {}
    text_cfg = _text_config(model, config.model_family)

    if config.model_family == "qwen3_5":
        pattern = re.compile(
            r"model\.language_model\.layers\.\d+\.(self_attn|linear_attn|mlp)\.([a-z_]+)"
        )
        for name, _module in model.named_modules():
            match = pattern.fullmatch(name)
            if match is None:
                continue
            block, proj = match[1], match[2]
            if block == "self_attn":
                allowed = config.attention_targets
            elif block == "linear_attn":
                allowed = config.linear_attn_targets
            else:
                allowed = config.mlp_targets
            if proj in allowed:
                names.append(name)
                counts[proj] = counts.get(proj, 0) + 1
        layer_types = list(getattr(text_cfg, "layer_types", ()))
        if not layer_types:
            raise RuntimeError("Qwen3.5 text_config is missing layer_types")
        full_layers = layer_types.count("full_attention")
        linear_layers = layer_types.count("linear_attention")
        total_layers = len(layer_types)
        expected = {
            **{name: full_layers for name in config.attention_targets},
            **{name: total_layers for name in config.mlp_targets},
            **{name: linear_layers for name in config.linear_attn_targets},
        }
        if counts != expected:
            raise RuntimeError(
                f"Unexpected Qwen3.5 language projection counts: {counts} != {expected}"
            )
        return names

    if config.model_family == "llama3":
        pattern = re.compile(r"model\.layers\.\d+\.(self_attn|mlp)\.([a-z_]+)")
        for name, _module in model.named_modules():
            match = pattern.fullmatch(name)
            if match is None:
                continue
            allowed = config.attention_targets if match[1] == "self_attn" else config.mlp_targets
            if match[2] in allowed:
                names.append(name)
                counts[match[2]] = counts.get(match[2], 0) + 1
        layers = int(text_cfg.num_hidden_layers)
        expected = {name: layers for name in (*config.attention_targets, *config.mlp_targets)}
        if counts != expected:
            raise RuntimeError(f"Unexpected Llama 3 projection counts: {counts} != {expected}")
        return names

    # gemma4 (covers both 12B and E4B via text_config layer counts)
    pattern = re.compile(r"model\.language_model\.layers\.\d+\.(self_attn|mlp)\.([a-z_]+)")
    for name, _module in model.named_modules():
        match = pattern.fullmatch(name)
        if match is None:
            continue
        allowed = config.attention_targets if match[1] == "self_attn" else config.mlp_targets
        if match[2] in allowed:
            names.append(name)
            counts[match[2]] = counts.get(match[2], 0) + 1
    layers = int(getattr(text_cfg, "num_hidden_layers", 48))
    kv_shared = int(getattr(text_cfg, "num_kv_shared_layers", 8 if layers == 48 else 0))
    expected_kv_counts = {layers, layers - kv_shared}
    non_kv = {
        name: layers
        for name in (*config.attention_targets, *config.mlp_targets)
        if name not in ("k_proj", "v_proj")
    }
    actual_non_kv = {k: v for k, v in counts.items() if k not in ("k_proj", "v_proj")}
    if (
        actual_non_kv != non_kv
        or counts.get("k_proj") not in expected_kv_counts
        or counts.get("v_proj") not in expected_kv_counts
    ):
        raise RuntimeError(f"Unexpected Gemma 4 language projection counts: {counts}")
    return names


def _add_lora(model: Any, config: TrainingConfig, peft: Any) -> tuple[Any, list[str]]:
    model.config.use_cache = False
    targets = _targets(model, config)
    model = peft.get_peft_model(
        model,
        peft.LoraConfig(
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=targets,
            task_type="CAUSAL_LM",
            bias="none",
        ),
    )
    model.peft_config["default"].base_model_name_or_path = config.model_id
    model.peft_config["default"].revision = config.revision
    if not any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("No language LoRA parameters to train")
    return model, targets


def _attention(
    model: Any, torch: Any, request: TrainingRequest, input_ids: list[int]
) -> tuple[str, list[dict[str, object]]]:
    family = request.config.model_family
    text_config = _text_config(model, family)
    observed = text_config._attn_implementation
    if not isinstance(observed, str):
        raise TypeError("Model attention implementation is unavailable")
    if request.attention_implementation is not None:
        if observed != request.attention_implementation:
            model.set_attn_implementation(request.attention_implementation)
        if text_config._attn_implementation != request.attention_implementation:
            raise RuntimeError("Model did not apply the smoke-selected attention implementation")
        return request.attention_implementation, []

    rule = request.config.throughput_rule
    if family == "gemma4":
        window = text_config.sliding_window
        length = window + 32
        if "sliding_attention" not in text_config.layer_types or length > request.config.max_seq_len:
            raise RuntimeError("Cannot verify attention across the Gemma sliding-window boundary")
    else:
        length = min(max(len(input_ids), 256), request.config.max_seq_len)
    ids = torch.tensor([(input_ids * math.ceil(length / len(input_ids)))[:length]], device="cuda")
    positions = torch.arange(length - 1, device="cuda")
    targets = ids[:, 1:].unsqueeze(-1)

    def sample() -> Any:
        logits = model(input_ids=ids, logits_to_keep=positions, use_cache=False).logits
        return torch.cat(
            [
                logit.float().log_softmax(dim=-1).gather(-1, target).cpu()
                for logit, target in zip(
                    logits.split(64, dim=1), targets.split(64, dim=1), strict=True
                )
            ],
            dim=1,
        )

    checks: list[dict[str, object]] = []
    model.eval()
    with torch.inference_mode():
        baseline = sample()
        for candidate in rule.attention_candidates:
            try:
                model.set_attn_implementation(candidate)
                if text_config._attn_implementation != candidate:
                    raise RuntimeError("Attention implementation was not applied")
                error = (sample() - baseline).abs().max().item()
                if not math.isfinite(error):
                    raise RuntimeError("Attention comparison produced nonfinite log-probabilities")
                checks.append(
                    {"candidate": candidate, "max_error_nat_per_token": error, "length": length}
                )
                if error <= rule.attention_max_error:
                    return candidate, checks
            except (RuntimeError, ImportError, ValueError, NotImplementedError) as exc:
                checks.append(
                    {"candidate": candidate, "error": type(exc).__name__, "length": length}
                )
            model.set_attn_implementation(observed)
    return observed, checks


def _callback(hf: Any, request: TrainingRequest) -> Any:
    config = request.config
    root = request.root / "checkpoints"

    def step_end(self: object, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        final_step = state.global_step >= state.max_steps
        paused = request.should_pause()
        if final_step or paused:
            control.should_save = True
            control.should_log = True
            if paused:
                control.should_training_stop = True
                control.should_evaluate = False
        return control

    def epoch_end(self: object, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        if (
            request.smoke
            or request.should_pause()
            or state.epoch is None
            or not math.isclose(state.epoch, round(state.epoch))
        ):
            return control
        if state.epoch > 0 and not any(
            "eval_loss" in event and event.get("step") == state.global_step
            for event in state.log_history
        ):
            control.should_evaluate = True
        return control

    def saved(self: object, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        path = root / f"checkpoint-{state.global_step}"
        if not is_committed(path):
            mark_checkpoint(path, state.global_step)
        complete = sorted(
            (checkpoint_step(item), item)
            for item in root.glob("checkpoint-*")
            if is_committed(item)
        )
        keep = config.recent_checkpoints + int(state.global_step >= state.max_steps)
        for step, old in complete[:-keep]:
            if step > 0:
                shutil.rmtree(old)

    def prediction_step(self: object, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if request.should_pause():
            raise EvaluationPaused

    return type(
        "CheckpointAndCutoff",
        (hf.TrainerCallback,),
        {
            "on_step_end": step_end,
            "on_epoch_end": epoch_end,
            "on_save": saved,
            "on_prediction_step": prediction_step,
        },
    )()


def _trainer_class(hf: Any) -> Any:
    base = hf.Trainer

    def evaluate(trainer: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return base.evaluate(trainer, *args, **kwargs)
        except EvaluationPaused:
            trainer.control.should_training_stop = True
            trainer.control.should_save = True
            return {}

    return type("CutoffAwareTrainer", (base,), {"evaluate": evaluate})


def _encoded_split(
    tokenizer: Any, rows: list[Example], config: TrainingConfig
) -> tuple[list[dict[str, list[int]]], dict[str, int], dict[str, tuple[int, int]]]:
    result = []
    counts: Counter[str] = Counter()
    work: dict[str, tuple[int, int]] = {}
    for row in rows:
        data = _encode(tokenizer, row, config)
        if data is not None:
            result.append(data)
            counts[row.level] += 1
            problem = codeforces_id(row.problem_id)
            tokens, examples = work.get(problem, (0, 0))
            work[problem] = tokens + len(data["input_ids"]), examples + 1
    if not result:
        raise RuntimeError("SFT split has no examples inside the context budget")
    return result, dict(counts), work


def _last_loss(history: list[dict[str, Any]], field: str) -> float | None:
    return next((float(row[field]) for row in reversed(history) if field in row), None)


def _freeze_visual(model: Any) -> None:
    visual = getattr(getattr(model, "model", model), "visual", None)
    if visual is not None:
        for param in visual.parameters():
            param.requires_grad = False


class TransformersLoRA:
    def _load_base(self, config: TrainingConfig, torch: Any, hf: Any) -> Any:
        loader = (
            hf.AutoModelForCausalLM
            if config.model_family == "llama3"
            else hf.AutoModelForImageTextToText
        )
        model = loader.from_pretrained(
            str(config.snapshot), local_files_only=True, device_map={"": 0}, dtype=torch.bfloat16
        )
        if config.model_family == "qwen3_5":
            _freeze_visual(model)
        return model

    def audit(self, config: TrainingConfig, example: Example) -> dict[str, object]:
        tokenizer = _tokenizer(config)
        row = _encode(tokenizer, example, config)
        if row is None:
            raise ValueError("Audit row exceeds configured max sequence length")
        tokens = [value for value in row["labels"] if value != -100]
        return {
            "item_id": example.item_id,
            "prompt_token_count": len(row["labels"]) - len(tokens),
            "assistant_token_ids": tokens,
            "assistant_loss_text": tokenizer.decode(tokens, skip_special_tokens=False),
        }

    def train(self, request: TrainingRequest) -> TrainingResult:
        torch = import_module("torch")
        try:
            return self._train(request, torch)
        except torch.cuda.OutOfMemoryError as exc:
            peak = torch.cuda.max_memory_reserved()
            total = torch.cuda.get_device_properties(0).total_memory
            raise TrialOOM(
                f"CUDA out of memory; peak_reserved_bytes={peak}, device_bytes={total}: {exc}"
            ) from exc

    def _train(self, request: TrainingRequest, torch: Any) -> TrainingResult:
        config = request.config
        hf = import_module("transformers")
        peft = import_module("peft")
        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Exactly one BF16 CUDA GPU is required")
        hf.set_seed(config.seed)
        tokenizer = _tokenizer(config)
        train, train_counts, work = _encoded_split(tokenizer, request.data.train, config)
        val, val_counts, _ = _encoded_split(tokenizer, request.data.val, config)
        hardware = torch.cuda.get_device_properties(0)
        torch.cuda.reset_peak_memory_stats()
        model = self._load_base(config, torch, hf)
        attention, attention_checks = _attention(model, torch, request, train[0]["input_ids"])
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        if (
            request.smoke
            and request.previous
            and request.previous.get("tokens_seen")
            and request.previous.get("attention_implementation") != attention
        ):
            raise RuntimeError("Smoke resume changed attention implementation")
        model, targets = _add_lora(model, config, peft)
        tracker = []
        if os.environ.get("MLFLOW_TRACKING_URI"):
            tracker.append("mlflow")
        args = hf.TrainingArguments(
            output_dir=str(request.root / "checkpoints"),
            per_device_train_batch_size=config.micro_batch,
            per_device_eval_batch_size=config.micro_batch,
            gradient_accumulation_steps=config.gradient_accumulation,
            num_train_epochs=config.epochs,
            max_steps=config.smoke_steps if request.smoke else -1,
            bf16=True,
            optim=config.optimizer,
            learning_rate=config.learning_rate,
            lr_scheduler_type=config.scheduler,
            warmup_steps=config.warmup_ratio,
            weight_decay=config.weight_decay,
            max_grad_norm=config.max_grad_norm,
            gradient_checkpointing=config.gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            eval_strategy="no",
            train_sampling_strategy="group_by_length" if config.group_by_length else "random",
            save_strategy="steps",
            save_steps=config.save_steps,
            save_only_model=False,
            load_best_model_at_end=False,
            logging_steps=config.logging_steps,
            seed=config.seed,
            run_name=request.root.name,
            data_seed=config.seed,
            ignore_data_skip=False,
            dataloader_num_workers=0,
            prediction_loss_only=True,
            include_num_input_tokens_seen="non_padding",
            report_to=tracker,
        )
        tensorboard = import_module("torch.utils.tensorboard").SummaryWriter(
            log_dir=str(request.root / "tensorboard")
        )
        callback_class = import_module("transformers.integrations").TensorBoardCallback
        tensorboard_callback = callback_class(tb_writer=tensorboard)
        tensorboard_callback.logging_dir = str(request.root / "tensorboard")
        trainer = _trainer_class(hf)(
            model=model,
            args=args,
            train_dataset=train,
            eval_dataset=val,
            data_collator=hf.DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100),
            processing_class=tokenizer,
            callbacks=[tensorboard_callback, _callback(hf, request)],
        )
        if request.should_pause():
            return TrainingResult(False, {"reason": "cutoff_before_optimizer"})
        previous_tokens = 0
        if request.checkpoint:
            state = json.loads((request.checkpoint / "trainer_state.json").read_bytes())
            previous_tokens = state.get("num_input_tokens_seen", 0)
        torch.cuda.synchronize()
        started = time.monotonic()
        trainer.train(
            resume_from_checkpoint=str(request.checkpoint) if request.checkpoint else None
        )
        torch.cuda.synchronize()
        elapsed = time.monotonic() - started
        state = trainer.state
        finished = state.global_step >= state.max_steps
        checkpoint = resume_checkpoint(request.root / "checkpoints")
        if checkpoint is None or checkpoint_step(checkpoint) != state.global_step:
            raise RuntimeError("Training ended without a valid checkpoint at the current step")
        if finished and not request.smoke:
            final_evaluated = any(
                "eval_loss" in event and event.get("step") == state.global_step
                for event in state.log_history
            )
            if not final_evaluated:
                if request.should_pause():
                    finished = False
                else:
                    finished = "eval_loss" in trainer.evaluate()
            if finished:
                trainer.save_model(str(request.root / "final_adapter"))
        used = state.num_input_tokens_seen - previous_tokens
        rate = used / elapsed if elapsed > 0 and used > 0 else None
        smoke_metrics: dict[str, object] = {}
        if request.smoke:
            past = request.previous or {}
            prior_seconds = past.get("smoke_train_seconds", 0)
            if previous_tokens and (
                past.get("tokens_seen") != previous_tokens
                or not isinstance(prior_seconds, (float, int))
                or prior_seconds <= 0
            ):
                raise RuntimeError("Smoke checkpoint has no matching timing report")
            train_seconds = float(prior_seconds) if isinstance(prior_seconds, (int, float)) else 0
            if used > 0:
                train_seconds += elapsed
            rate = state.num_input_tokens_seen / train_seconds if train_seconds else None
            eval_seconds = None
            if finished and not request.should_pause():
                evaluated_at = time.monotonic()
                metrics = trainer.evaluate()
                torch.cuda.synchronize()
                if "eval_loss" in metrics:
                    eval_seconds = time.monotonic() - evaluated_at
            finished = finished and eval_seconds is not None
            smoke_metrics = {
                "smoke_train_seconds": train_seconds,
                "eval_seconds": eval_seconds,
                "work_by_problem": work,
            }
        tokens_per_epoch = sum(len(row["input_ids"]) for row in train)
        return TrainingResult(
            finished,
            {
                "global_step": state.global_step,
                "epoch": state.epoch,
                "checkpoint": checkpoint.name,
                "eval_checkpoint": checkpoint.name if finished and not request.smoke else None,
                "train_loss": _last_loss(state.log_history, "loss"),
                "val_loss": _last_loss(state.log_history, "eval_loss"),
                "hardware": {
                    "gpu": hardware.name,
                    "memory_bytes": hardware.total_memory,
                    "cuda": torch.version.cuda,
                    "torch": torch.__version__,
                    "platform": platform.platform(),
                },
                "peak_vram_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_vram_reserved_bytes": torch.cuda.max_memory_reserved(),
                "lora_modules": targets,
                "method": config.strategy,
                "compute_dtype": config.compute_dtype,
                "attention_implementation": attention,
                "attention_checks": attention_checks,
                "retained_examples": {"train": len(train), "val": len(val)},
                "retained_examples_by_type": {"train": train_counts, "val": val_counts},
                "context_overflow": {
                    "train": len(request.data.train) - len(train),
                    "val": len(request.data.val) - len(val),
                },
                "tokens_per_epoch": tokens_per_epoch,
                "tokens_seen": state.num_input_tokens_seen,
                "tokens_per_second": rate,
                **smoke_metrics,
                "estimated_train_hours": config.epochs * tokens_per_epoch / rate / 3600
                if rate
                else None,
            },
        )


class TransformersQLoRA(TransformersLoRA):
    def _load_base(self, config: TrainingConfig, torch: Any, hf: Any) -> Any:
        quant = hf.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=config.qlora_quantization,
            bnb_4bit_use_double_quant=config.qlora_double_quant,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        loader = (
            hf.AutoModelForCausalLM
            if config.model_family == "llama3"
            else hf.AutoModelForImageTextToText
        )
        model = loader.from_pretrained(
            str(config.snapshot),
            local_files_only=True,
            device_map={"": 0},
            dtype=torch.bfloat16,
            quantization_config=quant,
        )
        if config.model_family == "qwen3_5":
            _freeze_visual(model)
        # Keep frozen non-4bit weights (embed_tokens, lm_head, norms) in bf16 instead of
        # prepare_model_for_kbit_training's fp32 upcast (+4.75 GiB weights + 5.51 GiB fp32 logits
        # on 27B Qwen3_5 with 248k vocab -> OOM on 48 GB A6000).
        for param in model.parameters():
            param.requires_grad = False
        if config.gradient_checkpointing:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        model.enable_input_require_grads()
        return model
