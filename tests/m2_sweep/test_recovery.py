from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from gx.m2_sweep.adapters import VllmSession
from gx.m2_sweep.plan import Candidates, SweepConfig, SweepUnit
from gx.m2_sweep.runner import ContextOverflow, JsonlResults, ModelFailure, SweepRunner


def candidates() -> Candidates:
    return Candidates.model_validate(
        yaml.safe_load(Path("configs/m2-sweep/candidates.yaml").read_bytes()), strict=True
    )


def test_sailor_budget_is_measured_for_each_prompt() -> None:
    sailor = next(c for c in candidates().candidates if c.id == "sailor2-8b")
    seen: list[dict[str, Any]] = []
    prompt_tokens = 2222

    def answer(request: httpx.Request) -> httpx.Response:
        import json

        body = json.loads(request.content)
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"count": prompt_tokens})
        seen.append(body)
        return httpx.Response(
            200,
            json={
                "model": sailor.model_id,
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 1},
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            },
        )

    with httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(answer)) as http:
        session = VllmSession(sailor, http, 0, [0])
        assert session.complete([], sailor.card_sampling, 42, 2048).tokens == 1
        assert seen[0]["max_tokens"] == 1858
        prompt_tokens = 3825
        with pytest.raises(ContextOverflow):
            session.complete([], sailor.card_sampling, 42, 2048)
        assert len(seen) == 1


def test_failed_models_go_to_end_with_one_retry(tmp_path: Path) -> None:
    from collections.abc import Iterator
    from contextlib import contextmanager
    from datetime import UTC, datetime

    from gx.m2_sweep.plan import Candidate
    from gx.m2_sweep.runner import Generator
    from gx.modules.m2_pilot.prompts import load_prompt_templates

    models = candidates().registry()
    first, second = list(models.entries)[:2]
    started = []

    class FailingServing:
        @contextmanager
        def open(self, candidate: Candidate) -> Iterator[Generator]:
            started.append(candidate.model_id)
            raise ModelFailure("startup", "mock failure", "log")
            yield

    class Clock:
        def now(self) -> datetime:
            return datetime(2026, 11, 26, tzinfo=UTC)

    config = SweepConfig.model_validate(
        yaml.safe_load(Path("configs/m2-sweep/configs.yaml").read_bytes()), strict=True
    )
    runner = SweepRunner(
        FailingServing(), load_prompt_templates(Path("prompts/m2_pilot"), "m2-pilot-v1"), Clock()
    )
    runner.run(
        models,
        config,
        [SweepUnit(m, "c1", "123/A", 42) for m in (first, second)],
        {},
        JsonlResults(tmp_path),
        "{}",
        lambda: False,
    )
    assert started == [first, second, first, second]
    assert (tmp_path / "generation_failures.json").read_text().count('"stage": "startup"') == 4


def test_sealion_fp8_compressed_tensors_candidate() -> None:
    sealion = next(c for c in candidates().candidates if c.id == "sea-lion-v4.5-27b")
    assert sealion.enabled is True
    assert sealion.model_id == "toeniant/Qwen-SEA-LION-v4.5-27B-IT-FP8-Dynamic"
    assert sealion.revision == "528c6eae1d2a24f1c328efdb2102ceadd454e30f"
    assert sealion.serving == "fp8-compressed-tensors"
    assert sealion.gpu_memory_utilization == 0.8
