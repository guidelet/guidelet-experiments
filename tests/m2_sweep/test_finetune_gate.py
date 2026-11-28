from datetime import datetime
from pathlib import Path

import pytest
import yaml

from gx.m2_sweep.finetune_gate import (
    Delta,
    PairedVerdict,
    Policy,
    Top2Smoke,
    paired_bootstrap,
    projected_finish,
    top2_decision,
)


def policy() -> Policy:
    return Policy.model_validate(
        yaml.safe_load(Path("configs/m2-sweep/finetune-gate.yaml").read_bytes()),
        strict=True,
    )


def test_paired_bootstrap_preserves_problem_clusters() -> None:
    config = policy().bootstrap
    rows = [
        PairedVerdict(item_id="a:L1", problem_id="a", base_overall=False, ft_overall=True),
        PairedVerdict(item_id="a:L2", problem_id="a", base_overall=False, ft_overall=True),
        PairedVerdict(item_id="b:L1", problem_id="b", base_overall=True, ft_overall=False),
    ]
    delta = paired_bootstrap(rows, config)
    assert delta == paired_bootstrap(reversed(rows), config)
    assert delta.delta == pytest.approx(1 / 3)
    assert delta.lower == -1
    assert delta.upper == 1
    assert delta.pairs == 3
    assert delta.problems == 2
    with pytest.raises(ValueError, match="Duplicate evaluation pair"):
        paired_bootstrap([*rows, rows[0]], config)


def test_top2_requires_a_zero_boundary_or_hau_approval_and_time() -> None:
    cfg = policy()
    now = datetime.fromisoformat("2026-11-28T20:00:00+07:00")
    zero_boundary = Delta(0.3, 0.4, 0.1, 0.0, 0.2, 40, 40)
    positive = Delta(0.3, 0.4, 0.1, 0.01, 0.2, 40, 40)
    assert top2_decision(zero_boundary, cfg, False, now, None)[0] == "eligible_ci_contains_zero"
    assert top2_decision(positive, cfg, False, now, None)[0] == "hold_requires_hau_approval"
    assert top2_decision(positive, cfg, True, now, None)[0] == "hold_requires_top2_smoke"
    short = Top2Smoke(train_hours=8, evaluation_hours=1)
    assert top2_decision(positive, cfg, True, now, short)[0] == (
        "eligible_hau_approved_within_deadline"
    )
    long = Top2Smoke(train_hours=9, evaluation_hours=1)
    reason, eta = top2_decision(positive, cfg, True, now, long)
    assert reason == "hold_misses_deadline"
    assert eta == datetime.fromisoformat("2026-11-29T12:35:00+07:00")
    assert projected_finish(now, 9.5, cfg.gpu_window) == datetime.fromisoformat(
        "2026-11-29T05:30:00+07:00"
    )
