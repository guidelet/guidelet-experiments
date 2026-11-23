"""Offline causal LM with a tiny embedding and linear vocabulary head."""

from collections.abc import Sequence
from time import perf_counter

import numpy as np
import numpy.typing as npt

from gx.modules.m2_pilot.parsers import ChatMessage
from gx.xai.config import Telemetry
from gx.xai.ports import Generation
from gx.xai.scoring import Encoding, TokenOffset

Array = npt.NDArray[np.float32]


class CpuFixture:
    """Deterministic cumulative-context causal LM with an active low-rank head delta."""

    def __init__(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        self.embedding: Array = rng.normal(0, 0.2, (256, 8)).astype(np.float32)
        head: Array = rng.normal(0, 0.2, (8, 256)).astype(np.float32)
        left = rng.normal(0, 0.2, (8, 2)).astype(np.float32)
        right = rng.normal(0, 0.2, (2, 256)).astype(np.float32)
        self.head: Array = head + left @ right
        self.generated = 0
        self.forwards = 0
        self.started = 0.0

    def render(self, messages: Sequence[ChatMessage]) -> str:
        """Apply the fixture chat template."""
        return "".join(f"<{row['role']}>\n{row['content']}\n" for row in messages) + "<assistant>\n"

    def encode(self, text: str) -> Encoding:
        """Encode each UTF-8 byte with its originating character interval."""
        offsets = tuple(TokenOffset(i, i + 1) for i, ch in enumerate(text) for _ in ch.encode())
        return Encoding(tuple(text.encode()), offsets)

    def decode(self, ids: tuple[int, ...]) -> str:
        """Decode the original UTF-8 bytes."""
        return bytes(ids).decode("utf-8", errors="replace")

    def output_offsets(self, ids: tuple[int, ...]) -> tuple[str, tuple[TokenOffset, ...]]:
        """Map byte tokens back to Unicode characters."""
        text = self.decode(ids)
        return text, self.encode(text).offsets

    def generate(self, prompt: str, max_tokens: int) -> Generation:
        """Supply deterministic captured output tokens for the orchestration fixture."""
        self.generated += 1
        if (
            "You are a strict debugging diagnostician" in prompt
            or "<requested_level>" not in prompt
        ):
            text = (
                '{"issue_id":"I1","status":"supported","requirement_at_risk":"sum",'
                '"relevant_region":"line 2","evidence_ids":["E1"],"diagnostic_summary":"sum"}'
            )
        else:
            text = '{"status":"ok","level":"L2","hint":"Kiểm tra tổng và giá trị đầu."}'
        ids = self.encode(text).ids
        return Generation(ids[:max_tokens], len(ids) > max_tokens)

    def _distributions(self, ids: tuple[int, ...], targets: tuple[int, ...]) -> Array:
        self.forwards += 1
        positions = np.asarray(targets)
        context = np.cumsum(self.embedding[list(ids)], axis=0)[positions - 1]
        logits = (context / np.sqrt(positions[:, None]).astype(np.float32)) @ self.head
        stable: Array = logits - logits.max(axis=1, keepdims=True)
        return stable - np.log(np.exp(stable).sum(axis=1, keepdims=True))

    def log_probs(self, ids: tuple[int, ...], targets: tuple[int, ...]) -> Sequence[float]:
        """Return the causal log probability of each target byte."""
        distributions = self._distributions(ids, targets)
        return tuple(float(distributions[i, ids[position]]) for i, position in enumerate(targets))

    def gradient(
        self, ids: tuple[int, ...], targets: tuple[int, ...], prompt_length: int
    ) -> Sequence[float]:
        """Compute the exact embedding gradient of the fixture objective."""
        probabilities = np.exp(self._distributions(ids, targets))
        target_ids = [ids[position] for position in targets]
        probabilities[np.arange(len(targets)), target_ids] -= 1
        gradients = -(probabilities @ self.head.T) / np.sqrt(np.asarray(targets)[:, None])
        gradient = gradients.mean(axis=0)
        return tuple(float(value) for value in self.embedding[list(ids[:prompt_length])] @ gradient)

    def measure_start(self) -> None:
        """Reset fixture measurements."""
        self.forwards = 0
        self.started = perf_counter()

    def measure_stop(self) -> Telemetry:
        """Return fixture timing and forward count."""
        return Telemetry(
            seconds=perf_counter() - self.started, forwards=self.forwards, peak_vram_bytes=0
        )
