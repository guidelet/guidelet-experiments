"""Stable manifests and verified dataset materialization."""

import hashlib
import json
from pathlib import Path

from gx.config import Dataset
from gx.ports import Hub, Json


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def content_manifest(files: list[Json], metadata: Json | None = None) -> Json:
    if metadata is None:
        return {"files": files, "sha256": canonical_hash(files)}
    payload = {"files": files, "metadata": metadata}
    return {**payload, "sha256": canonical_hash(payload)}


def make_manifest(root_value: str | Path, metadata: Json | None = None) -> Json:
    root = Path(root_value).resolve()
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
    return content_manifest(files, metadata)


def verify_manifest(root: str | Path, manifest: Json) -> Json:
    actual = make_manifest(root, manifest.get("metadata"))
    if actual != manifest:
        raise ValueError("Dataset content does not match manifest (file/size/SHA256 mismatch)")
    return actual


def materialize(
    dataset: Dataset, hub: Hub, synthetic_spec: Json | None = None
) -> tuple[Path | None, Json]:
    if dataset.source == "synthetic":
        spec = synthetic_spec or {"generator": "smoke-v1"}
        return None, {"source": "synthetic", "generator": spec, "sha256": canonical_hash(spec)}
    if dataset.source == "bundle":
        if dataset.path:
            bundle_path = Path(dataset.path)
            if bundle_path.is_file():
                resolved = bundle_path.resolve()
                return resolved, {
                    "source": "bundle",
                    "path": dataset.path,
                    "sha256": sha256_file(resolved),
                }
        spec = synthetic_spec or {"generator": "judge-bundle-v1"}
        return None, {"source": "bundle", "path": dataset.path, "sha256": canonical_hash(spec)}
    if dataset.source == "hf":
        assert dataset.repo is not None and dataset.revision is not None
        path = hub.snapshot(dataset.repo, dataset.revision)
        files = [
            {
                "file": file.relative_to(path).as_posix(),
                "size": file.stat().st_size,
                "sha256": sha256_file(file),
            }
            for file in sorted(path.rglob("*"))
            if file.is_file() and file.name not in {"manifest.json", ".gitattributes"}
        ]
        frozen_manifest = path / "manifest.json"
        declared = (
            json.loads(frozen_manifest.read_text(encoding="utf-8"))
            if frozen_manifest.exists()
            else None
        )
        manifest = content_manifest(files, declared.get("metadata") if declared else None)
        if declared is not None and declared != manifest:
            raise ValueError("HF snapshot does not match its frozen manifest")
    else:
        assert dataset.path is not None and dataset.manifest is not None
        path = Path(dataset.path).resolve()
        manifest = verify_manifest(
            path, json.loads(Path(dataset.manifest).read_text(encoding="utf-8"))
        )
    return path, {**dataset.model_dump(), "manifest": manifest}
