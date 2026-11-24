"""Hugging Face publication adapter for a completed training run."""

import json
import os
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

from gx.hintdata.teacher.adapters import atomic_write

from .domain import TrainingConfig
from .storage import read_json


def publish_run(root: Path, config: TrainingConfig) -> dict[str, object]:
    manifest = read_json(root / "training_manifest.json")
    plan = manifest.get("smoke_plan")
    if (
        manifest.get("status") != "complete"
        or not isinstance(plan, dict)
        or plan.get("recipe") != config.model_dump(mode="json")
    ):
        raise ValueError("Publication requires the complete full run and its original config")
    adapter = root / "final_adapter"
    files = sorted(path for path in adapter.rglob("*") if path.is_file())
    events = sorted((root / "tensorboard").rglob("events.out.tfevents.*"))
    if not (adapter / "adapter_model.safetensors").is_file() or not events:
        raise ValueError("Final adapter and TensorBoard event files are required")
    config_path = root / "resolved_config.json"
    atomic_write(config_path, (json.dumps(manifest["config"], indent=2), "\n"))
    files.extend(events)
    files.extend((root / "training_manifest.json", config_path))
    token = os.environ.get("HF_TOKEN")
    if not token and (token_path := os.environ.get("HF_TOKEN_PATH")):
        token = Path(token_path).read_text().strip()
    if not token:
        raise ValueError("Set HF_TOKEN or HF_TOKEN_PATH for private model publication")
    repo = config.publish_repo
    api = HfApi(token=token)
    api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
    existing = api.repo_info(repo, repo_type="model")
    if not existing.private:
        raise RuntimeError("The destination model repository is public")
    operations = [
        CommitOperationAdd(
            path_in_repo=(
                path.relative_to(adapter).as_posix()
                if path.is_relative_to(adapter)
                else path.relative_to(root).as_posix()
            ),
            path_or_fileobj=path,
        )
        for path in files
    ]
    commit = api.create_commit(
        repo_id=repo,
        repo_type="model",
        operations=operations,
        parent_commit=existing.sha,
        commit_message="Publish final M2 C-ft LoRA adapter",
    )
    info = api.repo_info(repo, repo_type="model", revision=commit.oid)
    if not info.private or any(
        operation.path_in_repo not in {entry.rfilename for entry in info.siblings or []}
        for operation in operations
    ):
        raise RuntimeError("Private model artifacts could not be verified after upload")
    report = {"url": f"https://huggingface.co/{repo}", "revision": info.sha, "private": True}
    atomic_write(root / "hf_publication.json", (json.dumps(report), "\n"))
    return report
