"""Private Guidelet repos, one unique branch per publication/run."""

import json
import os
import uuid
from pathlib import Path

from huggingface_hub import HfApi

from gx.data import make_manifest


def hf_token():
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    path = Path(os.environ.get("HF_TOKEN_PATH", str(Path.home() / ".secrets/hf_token")))
    return path.read_text(encoding="utf-8").strip() if path.exists() else None


def private_api(repo, repo_type, api=None):
    if not repo.startswith("guidelet/") or repo.count("/") != 1:
        raise ValueError("Only guidelet/<name> repos are allowed")
    api = api or HfApi(token=hf_token())
    api.create_repo(repo_id=repo, repo_type=repo_type, private=True, exist_ok=True)
    if not api.repo_info(repo_id=repo, repo_type=repo_type).private:
        raise ValueError("Refusing upload to an existing public repo")
    return api


def upload_private(folder, repo, repo_type, branch, api=None):
    api = private_api(repo, repo_type, api)
    api.create_branch(repo_id=repo, repo_type=repo_type, branch=branch, exist_ok=False)
    commit = api.upload_folder(
        repo_id=repo,
        repo_type=repo_type,
        revision=branch,
        folder_path=str(folder),
        commit_message=f"Immutable {branch}",
    )
    prefix = "datasets/" if repo_type == "dataset" else ""
    return commit.oid, f"https://huggingface.co/{prefix}{repo}/tree/{commit.oid}"


def push_model(folder, repo, run_id, meta, metrics, api=None):
    expected = f"guidelet/{meta['config']['module']}-{meta['config']['name']}"
    if repo != expected:
        raise ValueError(f"Expected model repo {expected}")
    card = Path(folder) / "README.md"
    with card.open("x", encoding="utf-8") as stream:
        stream.write(
            "---\nlicense: other\n---\n# Guidelet experiment\n\n"
            f"MLflow run_id: `{run_id}`\n\n"
            "## Configuration and lineage\n```json\n"
            + json.dumps(meta, ensure_ascii=False, indent=2)
            + "\n```\n\n## Metrics\n```json\n"
            + json.dumps(metrics, indent=2)
            + "\n```\n"
        )
    return upload_private(folder, repo, "model", f"run-{run_id}", api)


def freeze_dataset(folder, repo, api=None):
    import shutil
    import tempfile

    with tempfile.TemporaryDirectory() as temp:
        target = Path(temp) / "snapshot"
        shutil.copytree(folder, target, ignore=shutil.ignore_patterns(".git", ".cache"))
        manifest = make_manifest(target)
        (target / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return upload_private(target, repo, "dataset", f"freeze-{uuid.uuid4().hex}", api)
