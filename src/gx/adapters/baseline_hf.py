"""HF and parquet SDK boundary, with gating checked before weight downloads."""

import json
import math
import os
import shutil
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Protocol

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download, snapshot_download, try_to_load_from_cache
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError
from huggingface_hub.utils import filter_repo_objects

from gx.baseline.types import LicenseBlocked
from gx.ports import Json
from gx.serving_env import StorageCachePaths
from gx.validation import SHA

__all__ = [
    "WEIGHT_ALLOW_PATTERNS",
    "BaselineHF",
    "BaselineHfApiLike",
    "HfCardDataLike",
    "HfDatasetInfoLike",
    "HfModelInfoLike",
    "HfSiblingLike",
    "LicenseBlocked",
    "ModuleHF",
]

WEIGHT_ALLOW_PATTERNS: tuple[str, ...] = (
    "*.json",
    "*.safetensors",
    "*.model",
    "*.tiktoken",
    "*.txt",
    "*.jinja",
)
_GIB = 1024**3


class HfDatasetInfoLike(Protocol):
    @property
    def sha(self) -> str | None: ...


class HfSiblingLike(Protocol):
    @property
    def rfilename(self) -> str: ...
    @property
    def size(self) -> int | None: ...


class HfCardDataLike(Protocol):
    def get(self, key: str, default: object = ..., /) -> object: ...


class HfModelInfoLike(Protocol):
    @property
    def sha(self) -> str | None: ...
    @property
    def gated(self) -> str | bool | None: ...
    @property
    def siblings(self) -> Iterable[HfSiblingLike] | None: ...
    @property
    def card_data(self) -> HfCardDataLike | None: ...


class BaselineHfApiLike(Protocol):
    """Only the HfApi methods BaselineHF calls. SDK return objects stay opaque."""

    def dataset_info(self, repo_id: str, /) -> HfDatasetInfoLike: ...
    def list_repo_files(self, repo_id: str, /, *, repo_type: str, revision: str) -> list[str]: ...
    def model_info(
        self, repo_id: str, /, *, revision: str | None = None, files_metadata: bool = False
    ) -> HfModelInfoLike: ...
    def auth_check(self, *, repo_id: str, repo_type: str) -> object: ...


def _default_disk_free_bytes(path: Path) -> int:
    probe = path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    return shutil.disk_usage(probe).free


def _raise_if_gated(error: Exception, repo: str, context: str) -> None:
    is_http_denied = (
        isinstance(error, HfHubHTTPError)
        and error.response is not None
        and error.response.status_code in {401, 403}
    )
    if isinstance(error, GatedRepoError) or is_http_denied:
        raise LicenseBlocked(
            f"Access denied (gated 403) when {context} {repo!r}: "
            "accept license/terms on Hugging Face with active token (no fallback)"
        ) from error


class BaselineHF:
    def __init__(
        self,
        token: str | None,
        client: BaselineHfApiLike | None = None,
        *,
        cache_paths: StorageCachePaths | None = None,
        disk_margin_gb: float | None = None,
        disk_free_bytes: Callable[[Path], int] | None = None,
    ) -> None:
        self.token: str | bool = token or False
        self.client: BaselineHfApiLike = (
            client if client is not None else HfApi(token=self.token)
        )
        self.cache_paths = cache_paths
        self.disk_margin_gb = disk_margin_gb
        self._disk_free_bytes: Callable[[Path], int] = (
            disk_free_bytes if disk_free_bytes is not None else _default_disk_free_bytes
        )
        self._sibling_sizes: dict[tuple[str, str], list[tuple[str, int | None]]] = {}

    def _cache_dir(self) -> str | None:
        return self.cache_paths.hf_hub_cache if self.cache_paths is not None else None

    def _prepare_cache_env(self) -> str | None:
        if self.cache_paths is None:
            return None
        for env_key, raw_path in self.cache_paths.env_vars().items():
            Path(raw_path).mkdir(parents=True, exist_ok=True)
            os.environ[env_key] = raw_path
        return self.cache_paths.hf_hub_cache

    def _hub_download(self, repo: str, filename: str, revision: str) -> str:
        cache_dir = self._prepare_cache_env()
        if cache_dir is not None:
            return str(
                hf_hub_download(
                    repo, filename, revision=revision, token=self.token, cache_dir=cache_dir
                )
            )
        return str(hf_hub_download(repo, filename, revision=revision, token=self.token))

    def _fetch_verified_model_info(self, repo: str, sha: str) -> HfModelInfoLike:
        try:
            info = self.client.model_info(repo, revision=sha, files_metadata=True)
        except Exception as error:
            _raise_if_gated(error, repo, "inspecting")
            raise
        actual_sha = str(info.sha).strip() if info.sha is not None else ""
        if actual_sha != sha:
            raise RuntimeError(
                f"Pinned revision mismatch for {repo!r}: expected {sha}, HF returned {actual_sha!r}"
            )
        self._sibling_sizes[(repo, sha)] = [
            (s.rfilename, getattr(s, "size", None)) for s in (info.siblings or [])
        ]
        return info

    def revision(self, repo: str) -> str:
        return str(self.client.dataset_info(repo).sha)

    def latest_revision(self, repo: str) -> str:
        sha = self.client.model_info(repo).sha
        if not sha:
            raise RuntimeError(f"Missing model sha for {repo}")
        return str(sha)

    def rows(self, repo: str, revision: str, prefix: str) -> Iterator[Json]:
        files = sorted(self.client.list_repo_files(repo, repo_type="dataset", revision=revision))
        matched = [f for f in files if f.startswith(prefix) and f.endswith(".parquet")]
        if not matched:
            raise RuntimeError(f"No parquet files for {repo} @ {revision}: {prefix}")
        for filename in matched:
            path = hf_hub_download(
                repo, filename, repo_type="dataset", revision=revision, token=self.token
            )
            for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
                yield from batch.to_pylist()

    def _build_license_record(
        self, repo: str, sha: str, info: HfModelInfoLike, files: set[str]
    ) -> Json:
        card = info.card_data
        license_val = card.get("license", "unspecified") if card is not None else "unspecified"
        license_record: Json = {
            "repo": repo,
            "revision": sha,
            "gated": str(info.gated),
            "license": str(license_val),
            "card_url": f"https://huggingface.co/{repo}/blob/{sha}/README.md",
        }
        for filename in ["LICENSE", "LICENSE.txt"]:
            if filename in files:
                path = self._hub_download(repo, filename, sha)
                license_record["license_text"] = Path(path).read_text(encoding="utf-8")
                license_record["license_url"] = (
                    f"https://huggingface.co/{repo}/blob/{sha}/{filename}"
                )
                break
        if repo.startswith("nvidia/OpenCodeReasoning"):
            # Model card governs use even though its LICENSE file says Apache-2.0.
            license_record["governing_terms"] = "NVIDIA Open Model License Agreement (model card)"
            license_record["additional_terms"] = "Apache-2.0 (LICENSE file); preserve both"
        return license_record

    def _resolve_adapter(self, repo: str, sha: str, card: HfCardDataLike | None) -> Json:
        path = self._hub_download(repo, "adapter_config.json", sha)
        adapter = json.loads(Path(path).read_text(encoding="utf-8"))
        base: object = str(adapter["base_model_name_or_path"])
        if isinstance(base, str) and base.startswith(("/", ".")):
            base = card.get("base_model", "") if card is not None else ""
            if isinstance(base, list):
                base = base[0] if len(base) == 1 else ""
        if not isinstance(base, str) or base.count("/") != 1:
            raise RuntimeError(f"Cannot resolve adapter base for {repo}")
        base_info = self.resolve(base, self.latest_revision(base))
        return {
            "base_repo": base,
            "base_revision": base_info["revision"],
            "base_license": base_info["license_record"],
            "lora_rank": int(adapter["r"]),
        }

    def resolve(self, repo: str, revision: str) -> Json:
        if not revision or not revision.strip():
            raise ValueError(f"Pinned revision is required for resolving {repo!r}")
        sha = revision.strip()
        info = self._fetch_verified_model_info(repo, sha)
        # auth_check checks the already granted access; it does not request/accept terms.
        if info.gated:
            try:
                self.client.auth_check(repo_id=repo, repo_type="model")
            except Exception as error:
                raise LicenseBlocked(
                    f"Access/terms not accepted (gated) for {repo!r}; accept license on Hugging Face (no fallback)"
                ) from error
        files = {f.rfilename for f in info.siblings or []}
        try:
            license_record = self._build_license_record(repo, sha, info, files)
            result: Json = {"repo": repo, "revision": sha, "license_record": license_record}
            if "adapter_config.json" in files:
                result.update(self._resolve_adapter(repo, sha, info.card_data))
            else:
                result["weight_format"] = "full/merged model (no adapter_config.json)"
            return result
        except Exception as error:
            _raise_if_gated(error, repo, "resolving metadata of")
            raise

    def _uncached_bytes_for_repo(self, repo: str, revision: str, cache_dir: str | None) -> int:
        if (repo, revision) not in self._sibling_sizes:
            self._fetch_verified_model_info(repo, revision)
        siblings = self._sibling_sizes[(repo, revision)]
        matched = list(
            filter_repo_objects(
                siblings,
                allow_patterns=list(WEIGHT_ALLOW_PATTERNS),
                key=lambda item: item[0],
            )
        )
        missing_bytes = 0
        for filename, size in matched:
            cached = try_to_load_from_cache(
                repo_id=repo, filename=filename, revision=revision, cache_dir=cache_dir
            )
            if isinstance(cached, str) and Path(cached).is_file():
                continue
            if size is None:
                raise RuntimeError(
                    f"Missing file size metadata for {repo!r} @ {revision}: {filename!r}"
                )
            missing_bytes += int(size)
        return missing_bytes

    def _assert_disk_space(self, repos: list[tuple[str, str]], cache_dir: str | None) -> None:
        if self.disk_margin_gb is None:
            return
        missing_bytes = sum(
            self._uncached_bytes_for_repo(repo, rev, cache_dir) for repo, rev in repos
        )
        margin_bytes = math.ceil(self.disk_margin_gb * _GIB)
        needed_bytes = missing_bytes + margin_bytes
        target_dir = Path(cache_dir) if cache_dir is not None else Path.cwd()
        available_bytes = self._disk_free_bytes(target_dir)
        if available_bytes < needed_bytes:
            label = ", ".join(f"{repo}@{rev[:8]}" for repo, rev in repos)
            raise RuntimeError(
                f"Insufficient disk space at {target_dir} for {label}: "
                f"need {needed_bytes / _GIB:.2f} GiB ({needed_bytes} bytes, including "
                f"{self.disk_margin_gb:.2f} GiB margin), "
                f"available {available_bytes / _GIB:.2f} GiB ({available_bytes} bytes)"
            )

    def _snapshot_download(self, repo: str, revision: str, cache_dir: str | None) -> Path:
        patterns = list(WEIGHT_ALLOW_PATTERNS)
        if cache_dir is not None:
            path = Path(
                snapshot_download(
                    repo, revision=revision, token=self.token, allow_patterns=patterns, cache_dir=cache_dir
                )
            )
        else:
            path = Path(
                snapshot_download(repo, revision=revision, token=self.token, allow_patterns=patterns)
            )
        if path.parent.name == "snapshots" and SHA.fullmatch(path.name) and path.name != revision:
            raise RuntimeError(
                f"Downloaded snapshot revision mismatch for {repo!r}: expected {revision}, got {path.name!r}"
            )
        return path

    def download(self, resolved: Json) -> tuple[Path, Path | None]:
        # Never enable remote code or fall back to a different model/quantization.
        cache_dir = self._cache_dir()
        targets: list[tuple[str, str]] = [(str(resolved["repo"]), str(resolved["revision"]))]
        if resolved.get("base_repo"):
            targets.append((str(resolved["base_repo"]), str(resolved["base_revision"])))
        self._assert_disk_space(targets, cache_dir)
        cache_dir = self._prepare_cache_env()
        adapter = None
        if resolved.get("base_repo"):
            try:
                adapter = self._snapshot_download(
                    str(resolved["repo"]), str(resolved["revision"]), cache_dir
                )
            except Exception as error:
                _raise_if_gated(error, str(resolved["repo"]), "downloading adapter")
                raise
            repo, revision = str(resolved["base_repo"]), str(resolved["base_revision"])
        else:
            repo, revision = str(resolved["repo"]), str(resolved["revision"])
        try:
            base = self._snapshot_download(repo, revision, cache_dir)
        except Exception as error:
            _raise_if_gated(error, repo, "downloading weights of")
            raise
        return base, adapter


class ModuleHF(BaselineHF):
    """Strict pinned model source for framework modules; rejects unpinned adapter bases."""

    def _resolve_adapter(self, repo: str, sha: str, card: HfCardDataLike | None) -> Json:
        raise ValueError("adapter model chưa hỗ trợ trên đường module; cần pin base_revision")
