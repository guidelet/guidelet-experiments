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

from .checkpoints import checkpoint_step, is_committed, mark_checkpoint, resume_checkpoint
from .domain import Example, TrainingConfig, assistant_labels
from .job import TrainingRequest, TrainingResult

NO_THINK = "<|channel>thought\n<channel|>"
TURN_END = "<turn|>"


class EvaluationPaused(RuntimeError):
    """The GPU window closed during validation."""


def training_text(prefix: str, full: str) -> str:
    """Keep the inference prefix, including its empty thought channel, byte for byte."""
    if not prefix.endswith(NO_THINK) or not full.endswith(TURN_END + "\n"):
        raise ValueError("Unexpected Gemma 4 non-thinking chat template")
    header = prefix.removesuffix(NO_THINK)
    if not full.startswith(header):
        raise ValueError("Gemma full chat and generation chat disagree on the prompt")
    return prefix + full[len(header) :].removesuffix("\n")


def _tokenizer(config: TrainingConfig) -> Any:
    if not (config.snapshot / "model.safetensors").is_file():
        raise ValueError("Pinned Gemma snapshot is unavailable")
    return import_module("transformers").AutoTokenizer.from_pretrained(
        str(config.snapshot), local_files_only=True
    )


def _encode(
    tokenizer: Any, example: Example, config: TrainingConfig
) -> dict[str, list[int]] | None:
    messages = [message.model_dump() for message in example.messages]
    kwargs = {"tokenize": False, "enable_thinking": config.enable_thinking}
    prefix = tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True, **kwargs)
    formatted = tokenizer.apply_chat_template(messages, add_generation_prompt=False, **kwargs)
    text = training_text(prefix, formatted)
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    full_ids = tokenizer.encode(text, add_special_tokens=False)
    labels = assistant_labels(prefix_ids, full_ids, config.max_seq_len)
    return None if labels is None else {"input_ids": full_ids, "labels": labels}


def _targets(model: Any, config: TrainingConfig) -> list[str]:
    names = []
    pattern = re.compile(r"model\.language_model\.layers\.\d+\.(self_attn|mlp)\.([a-z_]+)")
    counts: dict[str, int] = {}
    for name, _module in model.named_modules():
        match = pattern.fullmatch(name)
        if match is None:
            continue
        allowed = config.attention_targets if match[1] == "self_attn" else config.mlp_targets
        if match[2] in allowed:
            names.append(name)
            counts[match[2]] = counts.get(match[2], 0) + 1
    expected = {
        name: 40 if name == "v_proj" else 48
        for name in (*config.attention_targets, *config.mlp_targets)
    }
    if counts != expected:
        raise RuntimeError(f"Unexpected Gemma 4 Unified language projection counts: {counts}")
    return names


def _prepare_model(config: TrainingConfig, torch: Any, hf: Any, peft: Any) -> tuple[Any, list[str]]:
    quant = hf.BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=config.quantization,
        bnb_4bit_use_double_quant=config.double_quant,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = hf.AutoModelForImageTextToText.from_pretrained(
        str(config.snapshot),
        local_files_only=True,
        quantization_config=quant,
        device_map={"": 0},
        dtype=torch.bfloat16,
    )
    model.config.use_cache = False
    targets = _targets(model, config)
    model = peft.prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=config.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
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
) -> tuple[list[dict[str, list[int]]], dict[str, int]]:
    result = []
    counts: Counter[str] = Counter()
    for row in rows:
        data = _encode(tokenizer, row, config)
        if data is not None:
            result.append(data)
            counts[row.level] += 1
    if not result:
        raise RuntimeError("SFT split has no examples inside the context budget")
    return result, dict(counts)


def _last_loss(history: list[dict[str, Any]], field: str) -> float | None:
    return next((float(row[field]) for row in reversed(history) if field in row), None)


class TransformersQLoRA:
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
        config = request.config
        hf = import_module("transformers")
        torch = import_module("torch")
        peft = import_module("peft")
        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Exactly one BF16 CUDA GPU is required")
        hf.set_seed(config.seed)
        tokenizer = _tokenizer(config)
        train, train_counts = _encoded_split(tokenizer, request.data.train, config)
        val, val_counts = _encoded_split(tokenizer, request.data.val, config)
        hardware = torch.cuda.get_device_properties(0)
        torch.cuda.reset_peak_memory_stats()
        model, targets = _prepare_model(config, torch, hf, peft)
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
            eval_strategy="no" if request.smoke else "steps",
            eval_steps=config.eval_steps,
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
        started = time.monotonic()
        trainer.train(
            resume_from_checkpoint=str(request.checkpoint) if request.checkpoint else None
        )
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
                "retained_examples": {"train": len(train), "val": len(val)},
                "retained_examples_by_type": {"train": train_counts, "val": val_counts},
                "context_overflow": {
                    "train": len(request.data.train) - len(train),
                    "val": len(request.data.val) - len(val),
                },
                "tokens_per_epoch": tokens_per_epoch,
                "tokens_seen": state.num_input_tokens_seen,
                "tokens_per_second": rate,
                "estimated_train_hours": config.epochs * tokens_per_epoch / rate / 3600
                if rate
                else None,
            },
        )
