"""Synthetic tests for G2.62 blind human-eval packaging and human-primary G2.19 gate."""

import hashlib
import json
import stat
from datetime import datetime
from pathlib import Path

import pytest

from gx.m2_sweep.finetune_gate import JudgeCalibrationMetrics, evaluate_human_gate
from gx.m2_sweep.human_eval import BlindKeyManifest, BlindPacketItem, build_blind_packets


def _synthetic_hints(path: Path, n: int, marker: str) -> None:
    rows = []
    for i in range(1, n + 1):
        rows.append(
            {
                "problem_id": f"{100 + i}/A",
                "hint": f"Goi y tong hop so {i} ({marker} text khong lo nguon).",
                "statement": f"Synthetic problem statement {i}.",
                "code": f"print({i})",
                "failing_test": {
                    "input": f"{i}\n",
                    "expected_output": f"{i + 1}\n",
                    "actual_output": f"{i}\n",
                },
                "references": [
                    {
                        "language": "PYTHON",
                        "code": f"print({i} + 1)",
                        "source": "synthetic",
                        "source_submission_id": f"sub-{i}",
                    }
                ],
                "machine_verdict": "WA",
                "language": "PYTHON",
            }
        )
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_g262_blind_packets_no_source_leak_and_key_444(tmp_path: Path) -> None:
    base_file = tmp_path / "synthetic_base_arm.jsonl"
    ft_file = tmp_path / "synthetic_ft_arm.jsonl"
    _synthetic_hints(base_file, 36, "phuong an mot")
    _synthetic_hints(ft_file, 36, "phuong an hai")

    pkt_dir = tmp_path / "packets"
    key_dir = tmp_path / "private_key"
    summary = build_blind_packets(
        base_file,
        ft_file,
        pkt_dir,
        key_dir,
        shuffle_seed=42,
        khoi_problems_count=20,
        khoi_sample_seed=42,
    )

    assert summary["hau_items"] == 72
    assert summary["khoi_items"] == 40
    assert summary["khoi_problems_count"] == 20

    hau_path = Path(str(summary["hau_packet"]))
    khoi_path = Path(str(summary["khoi_packet"]))
    key_path = Path(str(summary["private_key"]))
    sha_path = key_dir / "blind_key.private.json.sha256"

    # Key stored separately, chmod 444 (read-only), valid SHA256
    assert key_path.parent != hau_path.parent
    mode = stat.S_IMODE(key_path.stat().st_mode)
    assert (mode & stat.S_IWUSR) == 0
    actual_sha = hashlib.sha256(key_path.read_bytes()).hexdigest()
    assert actual_sha == summary["private_key_sha256"]
    assert actual_sha in sha_path.read_text(encoding="utf-8")

    # Verify packet schema and ZERO source leakage in filenames, IDs, JSON, or HTML
    for p in (hau_path, khoi_path, pkt_dir / "hau_labeling.html", pkt_dir / "khoi_labeling.html"):
        name_low = p.name.lower()
        assert "base" not in name_low and "ft" not in name_low
        text = p.read_text(encoding="utf-8")
        assert '"source":"base"' not in text
        assert '"source":"ft"' not in text
        assert "synthetic_base_arm" not in text
        assert "synthetic_ft_arm" not in text
    for line in hau_path.read_bytes().splitlines():
        raw_obj = json.loads(line)
        assert "source" not in raw_obj
        assert "problem_id" not in raw_obj
        assert "model_id" not in raw_obj

    hau_items = [
        BlindPacketItem.model_validate_json(line, strict=True)
        for line in hau_path.read_bytes().splitlines()
    ]
    khoi_items = [
        BlindPacketItem.model_validate_json(line, strict=True)
        for line in khoi_path.read_bytes().splitlines()
    ]
    assert len(hau_items) == 72
    assert len(khoi_items) == 40
    assert {it.item_id for it in khoi_items}.issubset({it.item_id for it in hau_items})

    # Verify order is genuinely shuffled (neither all-base-first nor strict base,ft alternation)
    key = BlindKeyManifest.model_validate_json(key_path.read_bytes(), strict=True)
    sources = [e.source for e in key.entries]
    assert sources != ["base"] * 36 + ["ft"] * 36
    assert sources != ["base", "ft"] * 36
    assert sources.count("base") == 36 and sources.count("ft") == 36

    # Verify Khoi subset contains BOTH base and ft for each of its 20 problems
    khoi_by_prob: dict[str, set[str]] = {}
    for e in key.entries:
        if e.in_khoi_subset:
            khoi_by_prob.setdefault(e.problem_id, set()).add(e.source)
    assert len(khoi_by_prob) == 20
    assert all(arms == {"base", "ft"} for arms in khoi_by_prob.values())


def test_g262_human_primary_gate_with_secondary_judge(tmp_path: Path) -> None:
    base_file = tmp_path / "b.jsonl"
    ft_file = tmp_path / "f.jsonl"
    _synthetic_hints(base_file, 36, "alpha")
    _synthetic_hints(ft_file, 36, "beta")

    pkt_dir = tmp_path / "packets"
    key_dir = tmp_path / "keys"
    summary = build_blind_packets(base_file, ft_file, pkt_dir, key_dir)
    key_path = Path(str(summary["private_key"]))
    key = BlindKeyManifest.model_validate_json(key_path.read_bytes(), strict=True)

    # Synthetic Hau labels: base passes 20/36, ft passes 32/36 (clear positive delta, CI > 0)
    hau_rows = []
    khoi_rows = []
    for e in key.entries:
        prob_num = int(e.problem_id.split("/")[0]) - 100
        ok = (prob_num <= 20) if e.source == "base" else (prob_num <= 32)
        row = {
            "item_id": e.item_id,
            "HCorrect": ok,
            "HInformative": True,
            "HConceal": True,
            "HComprehensible": True,
            "HOverall": ok,
            "notes": "",
        }
        hau_rows.append(row)
        if e.in_khoi_subset:
            khoi_rows.append(row)

    hau_labels = tmp_path / "hau.jsonl"
    khoi_labels = tmp_path / "khoi.jsonl"
    hau_labels.write_text("".join(json.dumps(r) + "\n" for r in hau_rows), encoding="utf-8")
    khoi_labels.write_text("".join(json.dumps(r) + "\n" for r in khoi_rows), encoding="utf-8")

    # Synthetic secondary 120b-low judge comparison
    judge_comp = tmp_path / "judge_comp.json"
    judge_comp.write_text(
        json.dumps(
            {
                "dataset": "guidelet/eval-hint-v1",
                "dataset_revision": "7c93f211f800fd2e977dc5d9465a1660099a8ddd",
                "selected_condition": "c2",
                "judge_config_sha256": "a" * 64,
                "pairs": [
                    {
                        "item_id": f"{100 + i}/A:L2",
                        "problem_id": f"{100 + i}/A",
                        "base_overall": i <= 28,
                        "ft_overall": i <= 30,
                    }
                    for i in range(1, 37)
                ],
            }
        ),
        encoding="utf-8",
    )

    smoke = tmp_path / "top2_smoke.json"
    smoke.write_text(json.dumps({"train_hours": 5.0, "evaluation_hours": 2.0}), encoding="utf-8")

    cal = [
        JudgeCalibrationMetrics(
            judge_name="120b-low",
            vs_annotator="hau",
            n=40,
            po=0.8000,
            tpr=0.9688,
            tnr=0.1250,
            always_true_baseline=0.8000,
        ),
        JudgeCalibrationMetrics(
            judge_name="120b-low",
            vs_annotator="khoi",
            n=40,
            po=0.7750,
            tpr=0.9677,
            tnr=0.1111,
            always_true_baseline=0.7750,
        ),
    ]

    result = evaluate_human_gate(
        Path("configs/m2-sweep/finetune-gate.yaml"),
        key_path,
        datetime.fromisoformat("2026-11-28T14:00:00+07:00"),
        hau_labels_path=hau_labels,
        khoi_labels_path=khoi_labels,
        judge_comparison_path=judge_comp,
        judge_calibration=cal,
        top2_smoke_path=smoke,
        hau_approved=False,
    )

    assert result["metric_source"] == "human_hoverall"
    assert result["primary_annotator"] == "hau"
    assert result["fallback_used"] is False
    assert result["base_rate"] == pytest.approx(20 / 36)
    assert result["ft_rate"] == pytest.approx(32 / 36)
    assert result["ci_contains_zero"] is False
    assert result["top2_decision"] == "hold_requires_hau_approval"
    assert result["khoi_overlap"] == {"overlap_items": 40, "raw_agreement_hoverall": 1.0}
    sec = result["secondary_judge_120b_low"]
    assert isinstance(sec, dict)
    assert sec["ci_contains_zero"] is True
    assert len(sec["calibration"]) == 2

    # Fallback mode when human labels are missing
    fb = evaluate_human_gate(
        Path("configs/m2-sweep/finetune-gate.yaml"),
        key_path,
        datetime.fromisoformat("2026-11-28T14:00:00+07:00"),
        hau_labels_path=None,
        judge_comparison_path=judge_comp,
        judge_calibration=cal,
        top2_smoke_path=smoke,
    )
    assert fb["fallback_used"] is True
    assert fb["metric_source"] == "judge_120b_low_fallback"
    assert "unavailable" in str(fb["limitation"])
    assert fb["top2_decision"] == "eligible_ci_contains_zero_within_deadline"


def test_g265_invalid_hints_excluded_auto_false_and_no_missing_pair_leak(tmp_path: Path) -> None:
    """G2.65: base/ft invalid cases; denominator 36 + paired-valid sensitivity + no leak."""
    base_rows = []
    ft_rows = []
    # Cases:
    # - 101/A, 102/A: base valid, ft invalid (parse_error)
    # - 103/A: base invalid (parse_error), ft valid
    # - 104/A: BOTH base and ft invalid (context_overflow)
    # - 105/A..136/A (32 problems): BOTH valid
    for i in range(1, 37):
        pid = f"{100 + i}/A"
        common = {
            "problem_id": pid,
            "statement": f"Synthetic problem statement {i}.",
            "code": f"print({i})",
            "failing_test": {
                "input": f"{i}\n",
                "expected_output": f"{i + 1}\n",
                "actual_output": f"{i}\n",
            },
            "references": [
                {
                    "language": "PYTHON",
                    "code": f"print({i} + 1)",
                    "source": "syn",
                    "source_submission_id": f"s-{i}",
                }
            ],
            "machine_verdict": "WA",
            "language": "PYTHON",
        }
        b_invalid = i in (3, 4)
        f_invalid = i in (1, 2, 4)
        base_rows.append(
            {
                **common,
                "status": "context_overflow" if i == 4 else ("parse_error" if b_invalid else "ok"),
                "hint": None if b_invalid else f"Goi y so {i} (nhanh mot).",
            }
        )
        ft_rows.append(
            {
                **common,
                "status": "context_overflow" if i == 4 else ("parse_error" if f_invalid else "ok"),
                "hint": None if f_invalid else f"Goi y so {i} (nhanh hai).",
            }
        )
    base_file = tmp_path / "arm_c_test.jsonl"
    ft_file = tmp_path / "arm_c_ft.jsonl"
    base_file.write_text("".join(json.dumps(r) + "\n" for r in base_rows), encoding="utf-8")
    ft_file.write_text("".join(json.dumps(r) + "\n" for r in ft_rows), encoding="utf-8")

    pkt_dir = tmp_path / "g265_packets"
    key_dir = tmp_path / "g265_keys"
    summary = build_blind_packets(
        base_file,
        ft_file,
        pkt_dir,
        key_dir,
        shuffle_seed=42,
        khoi_problems_count=20,
        khoi_sample_seed=42,
    )

    # Valid hints only: 34 base + 33 ft = 67 items in Hau packet; Khoi stratified 20 + 20 = 40
    assert summary["hau_items"] == 67
    assert summary["khoi_items"] == 40
    assert summary["khoi_stratification"] == {"base": 20, "ft": 20}
    assert summary["invalid_counts"] == {"base": 2, "ft": 3}

    key_path = Path(str(summary["private_key"]))
    key = BlindKeyManifest.model_validate_json(key_path.read_bytes(), strict=True)
    assert key.total_problems == 36
    assert len(key.invalid_entries) == 5
    assert {(e.problem_id, e.source) for e in key.invalid_entries} == {
        ("101/A", "ft"),
        ("102/A", "ft"),
        ("103/A", "base"),
        ("104/A", "base"),
        ("104/A", "ft"),
    }

    # Check NO source leak in packets, HTML, or packet_manifest (including missing-pair items!)
    hau_path = Path(str(summary["hau_packet"]))
    khoi_path = Path(str(summary["khoi_packet"]))
    pm_path = Path(str(summary["packet_manifest"]))
    leak_tokens = (
        "C-test",
        "C-ft",
        "arm_c_test",
        "arm_c_ft",
        '"source":"base"',
        '"source":"ft"',
        '"base"',
        '"ft"',
        "invalid_counts",
        "parse_error",
    )
    for p in (
        hau_path,
        khoi_path,
        pkt_dir / "hau_labeling.html",
        pkt_dir / "khoi_labeling.html",
        pm_path,
    ):
        txt = p.read_text(encoding="utf-8")
        for leaked in leak_tokens:
            assert leaked not in txt, f"Leaked {leaked} in {p.name}"

    # Verify lone (unpaired) valid hints 101/A, 102/A (base), 103/A (ft) have identical schema/IDs
    lone_ids = {e.item_id for e in key.entries if e.problem_id in {"101/A", "102/A", "103/A"}}
    assert len(lone_ids) == 3
    hau_objs = [json.loads(line) for line in hau_path.read_bytes().splitlines()]
    lone_positions = [idx for idx, obj in enumerate(hau_objs) if obj["item_id"] in lone_ids]
    assert len(lone_positions) == 3
    expected_keys = {
        "item_id",
        "hint",
        "statement",
        "code",
        "failing_test",
        "references",
        "machine_verdict",
        "language",
    }
    for obj in hau_objs:
        assert set(obj.keys()) == expected_keys
        assert "104/A" not in obj["statement"]  # both-invalid problem 104/A completely excluded

    # Label all 67 valid items True -> primary denom 36 (34/36 vs 33/36); sensitivity paired 32
    hau_labels_rows = [
        {
            "item_id": e.item_id,
            "HCorrect": True,
            "HInformative": True,
            "HConceal": True,
            "HComprehensible": True,
            "HOverall": True,
            "notes": "",
        }
        for e in key.entries
    ]
    hau_labels = tmp_path / "hau_67.jsonl"
    hau_labels.write_text("".join(json.dumps(r) + "\n" for r in hau_labels_rows), encoding="utf-8")

    res = evaluate_human_gate(
        Path("configs/m2-sweep/finetune-gate.yaml"),
        key_path,
        datetime.fromisoformat("2026-11-28T20:00:00+07:00"),
        hau_labels_path=hau_labels,
    )
    assert res["pairs"] == 36
    assert res["problems"] == 36
    assert res["base_rate"] == pytest.approx(34 / 36)
    assert res["ft_rate"] == pytest.approx(33 / 36)
    assert res["delta"] == pytest.approx(-1 / 36)
    assert res["invalid_counts"] == {
        "total_problems": 36,
        "base_invalid": 2,
        "ft_invalid": 3,
        "both_invalid": 1,
        "paired_valid_problems": 32,
    }
    sens = res["sensitivity_paired_valid"]
    assert isinstance(sens, dict)
    assert sens["pairs"] == 32
    assert sens["problems"] == 32
    assert sens["base_rate"] == pytest.approx(1.0)
    assert sens["ft_rate"] == pytest.approx(1.0)
    assert sens["delta"] == pytest.approx(0.0)

