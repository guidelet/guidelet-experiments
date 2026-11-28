"""Transformers, PEFT and torch adapter for text-only accepted-model inference."""

import inspect
from collections.abc import Sequence
from importlib import import_module
from time import perf_counter
from typing import cast

from gx.modules.m2_pilot.parsers import ChatMessage
from gx.xai.config import ModelConfig, Telemetry
from gx.xai.ports import Generation
from gx.xai.scoring import Encoding, SpanError, TokenOffset


class TransformersRuntime:
    """Score one pinned model with the accepted model adapter enabled for every pass."""

    def __init__(self, config: ModelConfig, seed: int, max_context: int) -> None:
        torch = import_module("torch")
        hf = import_module("transformers")
        peft = import_module("peft")
        self.torch = torch
        self.device = config.device
        self.max_context = max_context
        self.forwards = 0
        self.started = 0.0
        torch.manual_seed(seed)
        dtype = getattr(torch, config.dtype)
        access = {"revision": config.revision, "local_files_only": config.local_files_only}
        self.tokenizer = hf.AutoTokenizer.from_pretrained(config.model_id, **access)
        if not self.tokenizer.is_fast:
            raise ValueError("XAI requires a fast tokenizer with offset mapping")
        if not self.tokenizer.chat_template:
            raise ValueError("XAI requires a chat template in the pinned tokenizer")
        options: dict[str, object] = {"dtype": dtype, "device_map": {"": config.device}}
        if config.quantization == "nf4":
            options["quantization_config"] = hf.BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
        checkpoint = hf.AutoConfig.from_pretrained(config.model_id, **access)
        architectures = checkpoint.architectures or ()
        loader = hf.AutoModelForCausalLM
        if architectures:
            # Keep the checkpoint's native module layout, including text-only use
            # of conditional-generation wrappers such as Qwen3.5 and Gemma 4.
            loader = getattr(hf, architectures[0], None)
            if not isinstance(loader, type) or not issubclass(loader, hf.PreTrainedModel):
                raise ValueError(f"Unsupported checkpoint architecture: {architectures[0]}")
            if not issubclass(loader, hf.GenerationMixin):
                raise ValueError(f"Checkpoint architecture cannot generate: {architectures[0]}")
        base = loader.from_pretrained(config.model_id, config=checkpoint, **access, **options)
        self.keep_logits = "logits_to_keep" in inspect.signature(base.forward).parameters
        self.model = peft.PeftModel.from_pretrained(base, config.adapter, is_trainable=False)
        if not self.model.active_adapters or self.model.get_model_status().enabled is not True:
            raise ValueError("Expected the selected PEFT adapter to be active")
        self.input_embeddings = self.model.get_input_embeddings()
        if not isinstance(self.input_embeddings, torch.nn.Module):
            raise TypeError("XAI requires a hookable main input embedding layer")
        if getattr(base, "supports_gradient_checkpointing", False):
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        self._checkpoint_layers = tuple(
            module
            for module in self.model.modules()
            if getattr(module, "gradient_checkpointing", False)
            and callable(getattr(module, "_gradient_checkpointing_func", None))
        )
        self.model.requires_grad_(False)
        self.model.eval()

    def render(self, messages: Sequence[ChatMessage]) -> str:
        """Apply the pinned chat template with the original generation prefix."""
        rendered = self.tokenizer.apply_chat_template(
            list(messages), tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return cast(str, rendered)

    def encode(self, text: str) -> Encoding:
        """Tokenize rendered prompt once, keeping character offsets."""
        payload = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        return Encoding(
            tuple(payload.input_ids),
            tuple(TokenOffset(start, end) for start, end in payload.offset_mapping),
        )

    def decode(self, ids: tuple[int, ...]) -> str:
        """Decode without cleanup that could modify JSON whitespace."""
        return cast(
            str,
            self.tokenizer.decode(
                ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            ),
        )

    def output_offsets(self, ids: tuple[int, ...]) -> tuple[str, tuple[TokenOffset, ...]]:
        """Align original IDs with decoded text, including special IDs with zero width."""
        text = self.decode(ids)
        encoded = self.encode(text)
        specials = frozenset(self.tokenizer.all_special_ids)
        visible_ids = tuple(token_id for token_id in ids if token_id not in specials)
        if visible_ids == encoded.ids:
            offsets = iter(encoded.offsets)
            return text, tuple(
                TokenOffset(0, 0) if token_id in specials else next(offsets) for token_id in ids
            )
        # Generated token segmentation can differ from re-encoding. Prefix decoding
        # preserves original IDs, including tokens that jointly encode one character.
        offsets_list: list[TokenOffset] = []
        previous = pending = 0
        for end in range(1, len(ids) + 1):
            prefix = self.decode(ids[:end])
            stable = len(prefix.rstrip("\ufffd"))
            if not text.startswith(prefix[:stable]) or stable < previous:
                raise SpanError("Non-monotonic generated token alignment")
            offsets_list.append(TokenOffset(previous, stable))
            if stable > previous:
                for index in range(pending, end - 1):
                    offsets_list[index] = TokenOffset(previous, stable)
                pending = end
                previous = stable
            elif ids[end - 1] in specials and pending == end - 1:
                pending = end
        if previous != len(text):
            raise SpanError("Unalignable generated token suffix")
        return text, tuple(offsets_list)

    def generate(self, prompt: str, max_tokens: int) -> Generation:
        """Generate greedily with the active adapter and return original output IDs."""
        encoded = self.encode(prompt)
        if len(encoded.ids) + max_tokens > self.max_context:
            raise ValueError("Generation exceeds configured context")
        ids = self.torch.tensor([encoded.ids], device=self.device)
        with self.torch.no_grad():
            result = self.model.generate(
                input_ids=ids,
                attention_mask=self.torch.ones_like(ids),
                do_sample=False,
                max_new_tokens=max_tokens,
            )
        output = tuple(int(token) for token in result[0, len(encoded.ids) :].tolist())
        self.forwards += len(output)
        eos = self.model.generation_config.eos_token_id
        stop_ids = {eos} if isinstance(eos, int) else set(eos or [])
        return Generation(output, len(output) == max_tokens and output[-1] not in stop_ids)

    def _forward(
        self, ids: tuple[int, ...], targets: tuple[int, ...], *, gradient: bool
    ) -> tuple[object, object]:
        if len(ids) > self.max_context:
            raise ValueError("Scoring exceeds configured context")
        torch = self.torch
        tokens = torch.tensor([ids], device=self.device)
        positions = torch.tensor([index - 1 for index in targets], device=self.device)
        options: dict[str, object] = {"use_cache": False}
        embedding_output = None
        if gradient:
            # Intercept only the main embedding lookup. Retain input_ids so Gemma 4
            # computes its auxiliary token embeddings from the original IDs.
            def track(_module: object, _args: object, output: object) -> object:
                nonlocal embedding_output
                if embedding_output is None:
                    embedding_output = torch.as_tensor(output).detach().requires_grad_(True)
                    return embedding_output
                return output

            handle = self.input_embeddings.register_forward_hook(track)
        else:
            handle = None
        if self.keep_logits:
            options["logits_to_keep"] = positions
        if gradient:
            # Toggle only the checkpointing layers' own training flag so
            # GradientCheckpointingLayer activates while child Dropout/norm
            # submodules stay in deterministic eval mode.
            for layer in self._checkpoint_layers:
                layer.training = True
        try:
            result = self.model(input_ids=tokens, **options).logits[0]
            self.forwards += 1
        finally:
            if gradient:
                for layer in self._checkpoint_layers:
                    layer.training = False
            if handle is not None:
                handle.remove()
        logits = result if self.keep_logits else result[positions]
        target_ids = tokens[0, positions + 1]
        log_probs = torch.log_softmax(logits.float(), -1).gather(-1, target_ids[:, None])[:, 0]
        return log_probs, embedding_output

    def log_probs(self, ids: tuple[int, ...], targets: tuple[int, ...]) -> Sequence[float]:
        """Return causal gold-token log probabilities using one forward pass."""
        with self.torch.no_grad():
            values, _ = self._forward(ids, targets, gradient=False)
        return cast(list[float], self.torch.as_tensor(values).tolist())

    def gradient(
        self, ids: tuple[int, ...], targets: tuple[int, ...], prompt_length: int
    ) -> Sequence[float]:
        """Backpropagate mean gold-token log probability to the main embeddings."""
        torch = self.torch
        values, embeddings = self._forward(ids, targets, gradient=True)
        if embeddings is None:
            raise ValueError("Model did not call its input embedding layer")
        vector = torch.as_tensor(embeddings)
        (grad,) = torch.autograd.grad(torch.as_tensor(values).mean(), vector)
        if not bool(torch.isfinite(grad).all()) or not bool(grad[0, :prompt_length].any()):
            raise ValueError("Expected finite nonzero embedding gradients with adapter enabled")
        attribution = (grad.float() * vector.detach().float()).sum(-1)[0, :prompt_length]
        return cast(list[float], attribution.tolist())

    def measure_start(self) -> None:
        """Start a clean, synchronized runtime measurement."""
        if self.device == "cuda":
            self.torch.cuda.synchronize()
            self.torch.cuda.reset_peak_memory_stats()
        self.forwards = 0
        self.started = perf_counter()

    def measure_stop(self) -> Telemetry:
        """Read peak allocated memory and the synchronized execution time."""
        peak = 0
        if self.device == "cuda":
            self.torch.cuda.synchronize()
            peak = int(self.torch.cuda.max_memory_allocated())
        return Telemetry(
            seconds=perf_counter() - self.started, forwards=self.forwards, peak_vram_bytes=peak
        )
