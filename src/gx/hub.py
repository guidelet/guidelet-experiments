"""Application hub operations. External SDKs belong to adapters/."""

import json
import os
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Literal

from gx.data import make_manifest
from gx.ports import Hub, Json, Metrics


def hf_token() -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    path = Path(os.environ.get("HF_TOKEN_PATH", str(Path.home() / ".secrets/hf_token")))
    return path.read_text(encoding="utf-8").strip() if path.exists() else None


def run_repo_name(module: str, name: str) -> str:
    return f"guidelet/{module}-{name}"


def upload_private(
    folder: Path, repo: str, repo_type: Literal["model", "dataset"], branch: str, hub: Hub
) -> tuple[str, str]:
    result = hub.publish(folder, repo, repo_type, branch)
    return result.revision, result.url


def push_model(
    folder: Path, repo: str, run_id: str, meta: Json, metrics: Metrics, hub: Hub
) -> tuple[str, str]:
    expected = run_repo_name(str(meta["config"]["module"]), str(meta["config"]["name"]))
    if repo != expected:
        raise ValueError(f"Expected model repo {expected}")
    with (folder / "README.md").open("x", encoding="utf-8") as stream:
        stream.write(
            "---\nlicense: other\n---\n# Guidelet experiment\n\n"
            + f"MLflow run_id: `{run_id}`\n\n"
            + "## Configuration and lineage\n```json\n"
            + json.dumps(meta, ensure_ascii=False, indent=2)
            + "\n```\n\n## Metrics\n```json\n"
            + json.dumps(metrics, indent=2)
            + "\n```\n"
        )
    return upload_private(folder, repo, "model", f"run-{run_id}", hub)


def freeze_dataset(
    folder: Path, repo: str, hub: Hub, *, metadata: Json | None = None
) -> tuple[str, str]:
    with tempfile.TemporaryDirectory() as temp:
        target = Path(temp) / "snapshot"
        shutil.copytree(folder, target, ignore=shutil.ignore_patterns(".git", ".cache"))
        (target / "manifest.json").write_text(
            json.dumps(make_manifest(target, metadata), indent=2), encoding="utf-8"
        )
        return upload_private(target, repo, "dataset", f"freeze-{uuid.uuid4().hex}", hub)
