"""Single source of truth for storage_root cache directories and serving environment."""

import posixpath
from dataclasses import dataclass
from pathlib import Path


def _join_root(raw_root: str, *parts: str) -> str:
    if raw_root.startswith("/"):
        clean = raw_root.rstrip("/") or "/"
        return posixpath.join(clean, *parts)
    return str(Path(raw_root).joinpath(*parts))


def _validate_storage_root(storage_root: str | Path) -> str:
    raw = str(storage_root).strip()
    if any(ch in raw for ch in ("\n", "\r", "\t", "\0")):
        raise ValueError(f"storage_root must not contain control characters: {storage_root!r}")
    if not raw or not (raw.startswith("/") or Path(raw).is_absolute()):
        raise ValueError(f"storage_root must be absolute: {storage_root!r}")
    return raw


@dataclass(frozen=True)
class StorageCachePaths:
    """Resolved cache and scratch paths under a configured `storage_root`."""

    storage_root: str
    hf_home: str
    hf_hub_cache: str
    hf_xet_cache: str
    tmpdir: str
    uv_cache_dir: str

    @classmethod
    def from_storage_root(cls, storage_root: str | Path) -> "StorageCachePaths":
        raw = _validate_storage_root(storage_root)
        hf_home = _join_root(raw, "huggingface")
        return cls(
            storage_root=raw,
            hf_home=hf_home,
            hf_hub_cache=_join_root(hf_home, "hub"),
            hf_xet_cache=_join_root(hf_home, "xet"),
            tmpdir=_join_root(raw, "tmp"),
            uv_cache_dir=_join_root(raw, "uv-cache"),
        )

    def env_vars(self) -> dict[str, str]:
        return {
            "HF_HOME": self.hf_home,
            "HF_HUB_CACHE": self.hf_hub_cache,
            "HF_XET_CACHE": self.hf_xet_cache,
            "TMPDIR": self.tmpdir,
            "UV_CACHE_DIR": self.uv_cache_dir,
        }


@dataclass(frozen=True)
class ServingPlan:
    """Authoritative Python-computed plan for whether a run prepares serving and where caches live."""

    kind_name: str
    requires_serving: bool
    cache_paths: StorageCachePaths | None

    def format_lines(self) -> str:
        fields = {
            "kind_name": self.kind_name,
            "requires_serving": "true" if self.requires_serving else "false",
            "storage_root": self.cache_paths.storage_root if self.cache_paths else "",
            "hf_home": self.cache_paths.hf_home if self.cache_paths else "",
            "hf_hub_cache": self.cache_paths.hf_hub_cache if self.cache_paths else "",
            "hf_xet_cache": self.cache_paths.hf_xet_cache if self.cache_paths else "",
            "tmpdir": self.cache_paths.tmpdir if self.cache_paths else "",
            "uv_cache_dir": self.cache_paths.uv_cache_dir if self.cache_paths else "",
        }
        return "\n".join(f"{key}={value}" for key, value in fields.items())

