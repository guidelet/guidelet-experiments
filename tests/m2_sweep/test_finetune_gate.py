import json
import sys
from datetime import datetime
from pathlib import Path

import pytest
import yaml

from gx.m2_sweep.__main__ import main as sweep_main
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


def test_both_branches_enforce_deadline() -> None:
    cfg = policy()
    now = datetime.fromisoformat("2026-11-28T20:00:00+07:00")
    zero_boundary = Delta(0.3, 0.4, 0.1, 0.0, 0.2, 40, 40)
    positive = Delta(0.3, 0.4, 0.1, 0.01, 0.2, 40, 40)
    short = Top2Smoke(train_hours=8, evaluation_hours=1)
    long = Top2Smoke(train_hours=9, evaluation_hours=1)

    # Branch 1: CI contains 0 -> MUST still require smoke & finish before 29/11 10:00
    assert top2_decision(zero_boundary, cfg, False, now, None) == ("hold_requires_top2_smoke", None)
    reason_z_ok, eta_z_ok = top2_decision(zero_boundary, cfg, False, now, short)
    assert reason_z_ok == "eligible_ci_contains_zero_within_deadline"
    assert eta_z_ok == datetime.fromisoformat("2026-11-29T05:00:00+07:00")
    reason_z_late, eta_z_late = top2_decision(zero_boundary, cfg, False, now, long)
    assert reason_z_late == "hold_misses_deadline"
    assert eta_z_late == datetime.fromisoformat("2026-11-29T12:35:00+07:00")

    # Branch 2: CI > 0 -> requires Hau approval + smoke + finish before 29/11 10:00
    assert top2_decision(positive, cfg, False, now, short) == ("hold_requires_hau_approval", None)
    assert top2_decision(positive, cfg, True, now, None) == ("hold_requires_top2_smoke", None)
    assert top2_decision(positive, cfg, True, now, short)[0] == (
        "eligible_hau_approved_within_deadline"
    )
    reason_p_late, eta_p_late = top2_decision(positive, cfg, True, now, long)
    assert reason_p_late == "hold_misses_deadline"
    assert eta_p_late == datetime.fromisoformat("2026-11-29T12:35:00+07:00")

    assert projected_finish(now, 9.5, cfg.gpu_window) == datetime.fromisoformat(
        "2026-11-29T05:30:00+07:00"
    )


def test_runner_cli_finetune_gate_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    comp = tmp_path / "comp.json"
    comp.write_text(
        json.dumps(
            {
                "dataset": "guidelet/eval-hint-v1",
                "dataset_revision": "7c93f211f800fd2e977dc5d9465a1660099a8ddd",
                "selected_condition": "c2",
                "judge_config_sha256": "a" * 64,
                "pairs": [
                    {"item_id": "1:L2", "problem_id": "1/A", "base_overall": False, "ft_overall": True},
                    {"item_id": "2:L2", "problem_id": "2/A", "base_overall": True, "ft_overall": False},
                ],
            }
        ),
        encoding="utf-8",
    )
    smoke = tmp_path / "smoke.json"
    smoke.write_text(json.dumps({"train_hours": 6.0, "evaluation_hours": 1.0}), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gx.m2_sweep",
            "finetune-gate",
            "--comparison",
            str(comp),
            "--top2-smoke",
            str(smoke),
            "--now",
            "2026-11-28T20:00:00+07:00",
        ],
    )
    sweep_main()
    payload = json.loads(capsys.readouterr().out)
    assert payload["ci_contains_zero"] is True
    assert payload["top2_decision"] == "eligible_ci_contains_zero_within_deadline"
