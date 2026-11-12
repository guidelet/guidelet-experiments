"""Deterministic output snapshot tests for freeze_evaluations and render_report.

These tests lock exact byte outputs, JSON structures, and sequential publication order
on baseline before refactoring, guaranteeing behavioral equivalence.
"""

import hashlib
import json
from pathlib import Path
from typing import Literal

from gx.baseline.datasets import freeze_evaluations
from gx.baseline.report import render_report
from gx.ports import Json, Publication
from tests.fakes import FakeHub
from tests.test_baseline import FakeDatasetSource, FakeJudge


class RecordingHub(FakeHub):
    """Offline hub that records all publication operations in order."""

    def __init__(self) -> None:
        super().__init__()
        self.recorded_publications: list[dict[str, object]] = []

    def publish(
        self,
        folder: Path,
        repo: str,
        repo_type: Literal["model", "dataset"],
        branch: str,
    ) -> Publication:
        files = {
            p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*"))
            if p.is_file()
        }
        self.recorded_publications.append(
            {
                "action": "publish",
                "repo": repo,
                "repo_type": repo_type,
                "branch_prefix": branch.split("-")[0],
                "files": files,
            }
        )
        return Publication(
            "b" * 40,
            f"https://huggingface.co/{repo}/tree/{'b' * 40}",
        )


def test_freeze_evaluations_deterministic_snapshot(tmp_path: Path) -> None:
    hub = RecordingHub()
    result = freeze_evaluations(
        FakeDatasetSource(),
        hub,
        FakeJudge(),
        tmp_path,
        seed=42,
    )

    # 1. Lock exact sequence and targets of publications
    assert len(hub.recorded_publications) == 2
    assert hub.recorded_publications[0]["action"] == "publish"
    assert hub.recorded_publications[0]["repo"] == "guidelet/eval-codegen-v1"
    assert hub.recorded_publications[0]["repo_type"] == "dataset"
    assert hub.recorded_publications[0]["branch_prefix"] == "freeze"
    codegen_files = hub.recorded_publications[0]["files"]
    assert isinstance(codegen_files, dict)
    assert sorted(codegen_files.keys()) == ["manifest.json", "problems.json", "selection.json"]

    assert hub.recorded_publications[1]["action"] == "publish"
    assert hub.recorded_publications[1]["repo"] == "guidelet/eval-hint-v1"
    assert hub.recorded_publications[1]["repo_type"] == "dataset"
    assert hub.recorded_publications[1]["branch_prefix"] == "freeze"
    hint_files = hub.recorded_publications[1]["files"]
    assert isinstance(hint_files, dict)
    assert sorted(hint_files.keys()) == ["manifest.json", "problems.json", "selection.json"]

    # 2. Lock exact byte-level SHA256 of generated dataset files on disk (normalized to LF)
    disk_hashes = {
        p.relative_to(tmp_path).as_posix(): hashlib.sha256(
            p.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        for p in sorted(tmp_path.rglob("*"))
        if p.is_file()
    }
    expected_disk_hashes = {
        "codegen/problems.json": "403a6d0fb1ed4a4d8deed615bb81f328862570c716ccdf86525f2ad9d28ef8a3",
        "codegen/selection.json": "7a463cfed3e4ef2ad207d0e31c99b6b4b2183352257c8879ffc7079a18df7a21",
        "hint/problems.json": "2c557310feb1b807ae778ce525258bd48e208f55ee989c9e5649d3295a7acb7b",
        "hint/selection.json": "49c838f46cfe96b00acc92c51be3d05d68702d7240a70e9f4ebc3d39c7bee394",
    }
    assert disk_hashes == expected_disk_hashes

    # 3. Lock return dictionary structure and lineage
    assert result["codegen"] == {
        "source": "hf",
        "repo": "guidelet/eval-codegen-v1",
        "revision": "b" * 40,
    }
    assert result["codegen_url"] == f"https://huggingface.co/guidelet/eval-codegen-v1/tree/{'b' * 40}"
    assert result["hint"] == {
        "source": "hf",
        "repo": "guidelet/eval-hint-v1",
        "revision": "b" * 40,
    }
    assert result["hint_url"] == f"https://huggingface.co/guidelet/eval-hint-v1/tree/{'b' * 40}"

    source_hash = hashlib.sha256(
        json.dumps(result["source"], sort_keys=True).encode("utf-8")
    ).hexdigest()
    assert source_hash == "df09428463205bd7694b7072d356058498c3e2637f80d8ed1313871a896a8194"


def test_render_report_deterministic_snapshot() -> None:
    state: Json = {
        "status": "finished",
        "gpu_shared": True,
        "datasets": {
            "source": {"judge_unsupported": {"1000/A": "special checker"}},
            "codegen": {"repo": "guidelet/eval-codegen-v1", "revision": "a" * 40},
            "hint": {"repo": "guidelet/eval-hint-v1", "revision": "b" * 40},
        },
        "results": [
            {
                "module": "codegen",
                "model": "test-org/model-codegen",
                "status": "FINISHED",
                "size": "7B",
                "quantization": "fp8",
                "language": "cpp",
                "run_id": "1" * 32,
                "metrics": {
                    "n": 39,
                    "ac_count": 30,
                    "wilson_low": 0.60,
                    "wilson_high": 0.85,
                    "low_ac": 12,
                    "low_n": 14,
                    "mid_ac": 11,
                    "mid_n": 14,
                    "high_ac": 7,
                    "high_n": 12,
                    "ce_count": 2,
                    "tle_count": 3,
                    "parse_error_count": 5,
                    "mean_output_tokens": 512.4,
                    "mean_seconds": 4.25,
                    "peak_vram_mib": 18450.0,
                    "gpu_free_at_start_mib": 42000,
                },
            },
            {
                "module": "hint",
                "model": "test-org/model-hint",
                "status": "FINISHED",
                "size": "7B",
                "quantization": "none",
                "language": "vi",
                "run_id": "2" * 32,
                "manual_samples": "10/10 ok",
                "metrics": {
                    "n": 40,
                    "leaks_code_count": 0,
                    "vietnamese_count": 39,
                    "four_levels_count": 38,
                    "mean_length_chars": 1200.5,
                    "mean_length_words": 240.2,
                    "mean_seconds": 3.12,
                    "peak_vram_mib": 16200.0,
                    "gpu_free_at_start_mib": 41000,
                },
            },
            {
                "module": "codegen",
                "model": "skipped-org/model",
                "status": "SKIPPED",
                "reason": "license blocked",
            },
        ],
        "previous_results": [
            {
                "module": "codegen",
                "model": "old-org/model",
                "status": "FAILED",
                "reason": "ninja missing",
                "preparation_only": True,
            }
        ],
        "error": "none",
    }

    report = render_report(state)
    report_bytes = report.encode("utf-8")
    report_sha256 = hashlib.sha256(report_bytes).hexdigest()
    assert report_sha256 == "499a516beae58f97d8774d45f4c1a957d10faadadc3bd84a6a1398858d0e74b9"

    # Also assert exact content slices to verify critical sections
    assert "Trạng thái: finished" in report
    assert "gpu_shared=true. Ngân sách VRAM dùng đơn vị GiB (1024 MiB)." in report
    assert "test-org/model-codegen | 7B | fp8 | cpp | 30/39 (76.9%) | [60.0%, 85.0%]" in report
    assert "test-org/model-hint | 0/40 (0.0%) | 39/40 (97.5%) | 38/40 (95.0%) | 1200.5/240.2 | 3.12 | 16200 | 41000 | 22222222222222222222222222222222 | 10/10 ok | quantization=none" in report
    assert "- 1000/A: special checker" in report
    assert "- skipped-org/model: SKIPPED — license blocked" in report
    assert "- codegen old-org/model: FAILED — ninja missing. Bị skip ở bước chuẩn bị do ninja; chưa sinh output nào. Không tính lỗi môi trường thành pass@1=0 hoặc lộ code=0." in report
    assert "- Hạ tầng/dataset: none" in report
    assert "test-org/model-codegen\t30/39\t4.25 s\t18450 MiB\tfp8 W8A16 (Marlin/Ampere)" in report
    assert "test-org/model-hint\t0/40\t39/40\t\tquantization=none" in report


def test_render_report_minimal_snapshot() -> None:
    state: Json = {
        "status": "prepared",
        "datasets": {},
        "results": [],
    }
    report = render_report(state)
    report_sha256 = hashlib.sha256(report.encode("utf-8")).hexdigest()
    assert report_sha256 == "80850d68ed6cd664edc021b36d021aa49e104c67ee691cb5ff52ff2422759b2c"
    assert "Trạng thái: prepared" in report
    assert "Chưa ghi nhận đề bị loại khỏi mẫu số." in report
