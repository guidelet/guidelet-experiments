import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from gx.finetune.adapter import NO_THINK, training_text
from gx.finetune.audit import verify_template_hashes
from gx.finetune.checkpoints import MARKER, REQUIRED, mark_checkpoint, resume_checkpoint
from gx.finetune.domain import Example, TrainingConfig, assistant_labels, load_config, load_dataset
from gx.finetune.job import TrainingJob, TrainingRequest, TrainingResult
from gx.finetune.storage import LocalRunStore

YAML = Path("configs/finetune/qlora-c-ft.yaml")


def test_exact_non_thinking_boundary_and_assistant_loss() -> None:
    header = "<bos><|turn>user\nPrompt<turn|>\n<|turn>model\n"
    prefix = header + NO_THINK
    assert training_text(prefix, header + '{"hint":"Xem lại."}<turn|>\n') == (
        prefix + '{"hint":"Xem lại."}<turn|>'
    )
    assert assistant_labels([1, 2, 3], [1, 2, 3, 7, 8], 5) == [-100, -100, -100, 7, 8]
    assert assistant_labels([1, 2, 3], [1, 2, 3, 7, 8], 4) is None
    with pytest.raises(ValueError, match="boundary"):
        assistant_labels([1, 2, 3], [1, 2, 4, 7, 8], 5)


def test_config_validation() -> None:
    data = yaml.safe_load(YAML.read_bytes())
    del data["revision"]
    with pytest.raises(ValidationError, match="Field required"):
        TrainingConfig.model_validate(data)
    data["revision"] = load_config(YAML).revision
    data["gradient_accumulation"] = 16
    with pytest.raises(ValidationError, match="effective batch"):
        TrainingConfig.model_validate(data)


def _dataset(root: Path) -> None:
    outputs = {}
    for index, split in enumerate(("train", "val")):
        content = {
            "item_id": f"sample-{index}:L1",
            "sample_id": f"sample-{index}",
            "problem_id": f"codeforces-{index}A",
            "batch": 1,
            "level": "L1",
            "messages": [
                {"role": "system", "content": "Instructions"},
                {"role": "user", "content": "Problem"},
                {"role": "assistant", "content": "Hint"},
            ],
        }
        raw = (json.dumps(content) + "\n").encode()
        (root / f"sft_{split}.jsonl").write_bytes(raw)
        outputs[split] = {"sha256": hashlib.sha256(raw).hexdigest()}
    path = root / "sft_manifest.json"
    path.write_text(
        json.dumps(
            {
                "outputs": outputs,
                "judge": {
                    "model_id": "qwen",
                    "revision": "a" * 40,
                    "prompt_version": "m2-judge-lak-v1",
                },
            }
        ),
        encoding="utf-8",
    )


def test_dataset_checksum(tmp_path: Path) -> None:
    _dataset(tmp_path)
    assert len(load_dataset(tmp_path).sha256) == 3
    (tmp_path / "sft_val.jsonl").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_dataset(tmp_path)


@pytest.mark.parametrize("suffix", ["", ".txt"])
def test_audit_checks_published_template_fingerprints(tmp_path: Path, suffix: str) -> None:
    folder = tmp_path / "v1"
    folder.mkdir()
    fingerprints = {}
    for name in ("diagnose_system", "diagnose_user", "hint_system", "hint_user"):
        content = name.encode()
        (folder / f"{name}.txt").write_bytes(content)
        fingerprints[f"prompt:v1:{name}{suffix}"] = {"sha256": hashlib.sha256(content).hexdigest()}
    verify_template_hashes(tmp_path, "v1", fingerprints)
    (folder / "hint_user.txt").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="mismatched teacher prompt"):
        verify_template_hashes(tmp_path, "v1", fingerprints)


class Clock:
    def now(self) -> datetime:
        return datetime(2026, 11, 24, tzinfo=UTC)


def _checkpoint(root: Path, step: int) -> Path:
    path = root / "checkpoints" / f"checkpoint-{step}"
    path.mkdir(parents=True)
    for name in REQUIRED:
        (path / name).write_bytes(b"payload")
    (path / "trainer_state.json").write_text(
        json.dumps({"global_step": step, "epoch": 0.5}), encoding="utf-8"
    )
    return path


def test_resume_complete_checkpoint_and_provenance(tmp_path: Path) -> None:
    _dataset(tmp_path)
    dataset = load_dataset(tmp_path)
    root = tmp_path / "run"
    root.mkdir()
    config = load_config(YAML)

    class Backend:
        def audit(self, config: TrainingConfig, example: Example) -> dict[str, object]:
            raise AssertionError("training does not perform interactive audit")

        def train(self, request: TrainingRequest) -> TrainingResult:
            if request.checkpoint is None:
                mark_checkpoint(_checkpoint(root, 200), 200)
                (_checkpoint(root, 201) / MARKER).touch()
                return TrainingResult(False, {"global_step": 200})
            assert request.checkpoint == root / "checkpoints/checkpoint-200"
            assert json.loads((request.checkpoint / "trainer_state.json").read_bytes()) == {
                "global_step": 200,
                "epoch": 0.5,
            }
            assert all((request.checkpoint / name).is_file() for name in REQUIRED)
            mark_checkpoint(_checkpoint(root, 400), 400)
            return TrainingResult(True, {"global_step": 400, "train_loss": 0.7, "val_loss": 0.8})

    store = LocalRunStore(root)
    job = TrainingJob(Backend(), store, Clock())
    assert job.run(config, dataset, root, "main-sha", False, lambda: False)["status"] == "paused"
    assert resume_checkpoint(root / "checkpoints") == root / "checkpoints/checkpoint-200"
    result = job.run(config, dataset, root, "main-sha", False, lambda: False)
    assert result["status"] == "complete"
    assert result["resumed_from"] == "checkpoint-200"
    assert result["git_sha"] == "main-sha"
    assert result["model_id"] == config.model_id
    assert result["revision"] == config.revision
    assert result["sft_sha256"] == dataset.sha256
    assert result["judge"] == dataset.judge.model_dump()
    assert result["examples_by_type"] == {"train": {"L1": 1}, "val": {"L1": 1}}
    with pytest.raises(ValueError, match="identical SHA"):
        job.run(config, dataset, root, "changed-sha", False, lambda: False)
