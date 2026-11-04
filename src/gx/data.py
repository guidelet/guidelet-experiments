"""Stable manifests and verified dataset materialization."""

import hashlib
import json
from pathlib import Path


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def make_manifest(root):
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError("Dataset root must be a directory")
    files = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Dataset symlinks are forbidden: {path}")
        if path.is_file() and path.name not in {"manifest.json", ".gitattributes"}:
            if ".git" in path.relative_to(root).parts or ".cache" in path.relative_to(root).parts:
                continue
            files.append(
                {
                    "file": path.relative_to(root).as_posix(),
                    "size": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    return {"files": files, "sha256": canonical_hash(files)}


def verify_manifest(root, manifest):
    actual = make_manifest(root)
    if actual != manifest:
        raise ValueError("Dataset content does not match manifest (file/size/SHA256 mismatch)")
    return actual


def materialize(dataset, token=None, synthetic_spec=None):
    if dataset.source == "synthetic":
        spec = synthetic_spec or {"generator": "smoke-v1"}
        return None, {"source": "synthetic", "generator": spec, "sha256": canonical_hash(spec)}
    if dataset.source == "hf":
        from huggingface_hub import snapshot_download

        path = Path(
            snapshot_download(
                repo_id=dataset.repo, repo_type="dataset", revision=dataset.revision, token=token
            )
        )
        # HF cache files are symlinks: hash the pinned contents rather than copying them.
        files = []
        for file in sorted(path.rglob("*")):
            if file.is_file() and file.name not in {"manifest.json", ".gitattributes"}:
                files.append(
                    {
                        "file": file.relative_to(path).as_posix(),
                        "size": file.stat().st_size,
                        "sha256": sha256_file(file),
                    }
                )
        manifest = {"files": files, "sha256": canonical_hash(files)}
        frozen_manifest = path / "manifest.json"
        if frozen_manifest.exists():
            expected = json.loads(frozen_manifest.read_text(encoding="utf-8"))
            if expected != manifest:
                raise ValueError("HF snapshot does not match its frozen manifest")
    else:
        path = Path(dataset.path).resolve()
        manifest = verify_manifest(path, json.loads(Path(dataset.manifest).read_text("utf-8")))
    return path, {**dataset.model_dump(), "manifest": manifest}
