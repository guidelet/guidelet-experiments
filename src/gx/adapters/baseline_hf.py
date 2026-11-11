"""HF and parquet SDK boundary, with gating checked before weight downloads."""

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Protocol

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from gx.baseline.types import LicenseBlocked
from gx.ports import Json

__all__ = [
    "BaselineHF",
    "BaselineHfApiLike",
    "HfCardDataLike",
    "HfDatasetInfoLike",
    "HfModelInfoLike",
    "HfSiblingLike",
    "LicenseBlocked",
]


class HfDatasetInfoLike(Protocol):
    @property
    def sha(self) -> str | None: ...


class HfSiblingLike(Protocol):
    @property
    def rfilename(self) -> str: ...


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
    def model_info(self, repo_id: str, /) -> HfModelInfoLike: ...
    def auth_check(self, *, repo_id: str, repo_type: str) -> object: ...


class BaselineHF:
    def __init__(self, token: str | None, client: BaselineHfApiLike | None = None) -> None:
        self.token: str | bool = token or False
        self.client: BaselineHfApiLike = (
            client if client is not None else HfApi(token=self.token)
        )

    def revision(self, repo: str) -> str:
        return str(self.client.dataset_info(repo).sha)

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

    def resolve(self, repo: str) -> Json:
        info = self.client.model_info(repo)
        sha = str(info.sha)
        # auth_check checks the already granted access; it does not request/accept terms.
        if info.gated:
            try:
                self.client.auth_check(repo_id=repo, repo_type="model")
            except Exception as error:
                raise LicenseBlocked(f"Access/terms not accepted: {repo}") from error
        files = {f.rfilename for f in info.siblings or []}
        card = info.card_data
        license_val = card.get("license", "unspecified") if card is not None else "unspecified"
        license_record = {
            "repo": repo,
            "revision": sha,
            "gated": str(info.gated),
            "license": str(license_val),
            "card_url": f"https://huggingface.co/{repo}/blob/{sha}/README.md",
        }
        for filename in ["LICENSE", "LICENSE.txt"]:
            if filename in files:
                path = hf_hub_download(repo, filename, revision=sha, token=self.token)
                license_record["license_text"] = Path(path).read_text(encoding="utf-8")
                license_record["license_url"] = (
                    f"https://huggingface.co/{repo}/blob/{sha}/{filename}"
                )
                break
        if repo.startswith("nvidia/OpenCodeReasoning"):
            # Model card governs use even though its LICENSE file says Apache-2.0.
            license_record["governing_terms"] = "NVIDIA Open Model License Agreement (model card)"
            license_record["additional_terms"] = "Apache-2.0 (LICENSE file); preserve both"
        result: Json = {"repo": repo, "revision": sha, "license_record": license_record}
        if "adapter_config.json" in files:
            path = hf_hub_download(repo, "adapter_config.json", revision=sha, token=self.token)
            adapter = json.loads(Path(path).read_text(encoding="utf-8"))
            base: object = str(adapter["base_model_name_or_path"])
            if isinstance(base, str) and base.startswith(("/", ".")):
                base = card.get("base_model", "") if card is not None else ""
                if isinstance(base, list):
                    base = base[0] if len(base) == 1 else ""
            if not isinstance(base, str) or base.count("/") != 1:
                raise RuntimeError(f"Cannot resolve adapter base for {repo}")
            base_info = self.resolve(base)
            result.update(
                base_repo=base,
                base_revision=base_info["revision"],
                base_license=base_info["license_record"],
                lora_rank=int(adapter["r"]),
            )
        else:
            result["weight_format"] = "full/merged model (no adapter_config.json)"
        return result

    def download(self, resolved: Json) -> tuple[Path, Path | None]:
        weights = ["*.json", "*.safetensors", "*.model", "*.tiktoken", "*.txt", "*.jinja"]
        # Never enable remote code or fall back to a different model/quantization.
        adapter = None
        if resolved.get("base_repo"):
            adapter = Path(
                snapshot_download(
                    resolved["repo"],
                    revision=resolved["revision"],
                    token=self.token,
                    allow_patterns=weights,
                )
            )
            repo, revision = resolved["base_repo"], resolved["base_revision"]
        else:
            repo, revision = resolved["repo"], resolved["revision"]
        base = Path(
            snapshot_download(repo, revision=revision, token=self.token, allow_patterns=weights)
        )
        return base, adapter
