from pathlib import Path
from typing import Final

import pytest

from gx.finetune.__main__ import training_strategies
from gx.finetune.adapter import TransformersLoRA, TransformersQLoRA
from gx.finetune.domain import StrategyName, assistant_labels, load_config
from gx.finetune.throughput import SmokeTrial, choose, needs_qlora

CONFIG = Path("configs/finetune/qlora-c-ft.yaml")
BF16: Final = "transformers_bf16_lora"
QLORA: Final = "transformers_qlora"


def trials(
    tokens: int,
    evaluation: float = 1,
    method: StrategyName = BF16,
    tok_s: float = 10,
) -> list[SmokeTrial]:
    return [SmokeTrial(strategy=method, micro_batch=4, status="oom")] + [
        SmokeTrial(
            strategy=method,
            micro_batch=batch,
            status="ok",
            tokens_per_second=tok_s,
            eval_seconds=evaluation,
            attention_implementation="sdpa",
            peak_vram_reserved_bytes=44 * 1024**3,
            work_by_problem={name: (tokens, 32) for name in ("1/A", "2/A", "3/A")},
        )
        for batch in (2, 1)
    ]


def test_yaml_selects_both_registered_strategies() -> None:
    config = load_config(CONFIG)
    strategies = training_strategies()
    assert type(strategies.get(config.strategy)) is TransformersLoRA
    configured = config.model_copy(update={"strategy": config.throughput_rule.fallback_strategy})
    assert type(strategies.get(configured.strategy)) is TransformersQLoRA


@pytest.mark.parametrize(
    ("tokens", "epochs", "is_subset"),
    [
        (100_000, 2, False),
        (200_000, 1, False),
        (400_000, 1, True),
    ],
)
def test_locked_epoch_and_subset_branches(tokens: int, epochs: int, is_subset: bool) -> None:
    config = load_config(CONFIG)
    primary = trials(tokens)
    measurements = primary + (trials(tokens, method=QLORA) if is_subset else [])
    selection = choose(config, measurements, {"99/A"})
    assert selection.strategy == BF16
    assert selection.micro_batch == 2
    assert selection.gradient_accumulation == 16
    assert selection.epochs == epochs
    assert selection.estimated_hours <= 26
    assert (selection.problems is not None) is is_subset
    assert selection == choose(config, measurements, {"99/A"})
    if selection.problems:
        assert set(selection.problems) <= {"1/A", "2/A", "3/A"}
        assert "99/A" not in selection.problems


def test_conditional_fallback_for_bf16_oom_or_slow_epoch() -> None:
    config = load_config(CONFIG)
    primary = [SmokeTrial(strategy=BF16, micro_batch=batch, status="oom") for batch in (4, 2, 1)]
    assert needs_qlora(config, primary)
    assert choose(config, primary + trials(400_000, method=QLORA), set()).strategy == QLORA

    slow = trials(400_000)
    assert needs_qlora(config, slow)
    selected = choose(config, slow + trials(400_000, method=QLORA, tok_s=20), set())
    assert selected.strategy == QLORA and selected.epochs == 1
    capable = trials(100_000)
    assert not needs_qlora(config, capable)
    with pytest.raises(ValueError, match="locked method"):
        choose(config, capable + trials(100_000, method=QLORA), set())


def test_eval_cost_overlap_and_vram_cap() -> None:
    config = load_config(CONFIG)
    measurements = trials(140_000, evaluation=6000)
    assert choose(config, measurements, {"99/A"}).epochs == 1
    with pytest.raises(ValueError, match="overlap validation"):
        choose(config, measurements, {"2/A"})
    measurements[1] = measurements[1].model_copy(
        update={"peak_vram_reserved_bytes": 44 * 1024**3 + 1}
    )
    assert choose(config, measurements, set()).micro_batch == 1


def test_group_by_length_preserves_mask() -> None:
    assert load_config(CONFIG).group_by_length
    rows = [([1, 2], [1, 2, 7, 8, 9]), ([3], [3, 4]), ([6, 5], [6, 5, 8])]
    before = {tuple(full): assistant_labels(prefix, full, 6) for prefix, full in rows}
    grouped = sorted(rows, key=lambda row: len(row[1]))
    after = {tuple(full): assistant_labels(prefix, full, 6) for prefix, full in grouped}
    assert before == after
