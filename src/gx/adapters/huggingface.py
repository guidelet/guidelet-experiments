"""HF SDK boundary. Index writes use compare-and-swap against pinned repo HEAD."""

import io
from pathlib import Path
from typing import Literal, Protocol

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download, snapshot_download
from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError, RepositoryNotFoundError

from gx.catalog import parse_csv, records_csv
from gx.ports import ConcurrentUpdate, HubSnapshot, Json, Publication


class HfRepoInfoLike(Protocol):
    @property
    def private(self) -> bool | None: ...
    @property
    def sha(self) -> str | None: ...


class HfCommitInfoLike(Protocol):
    @property
    def oid(self) -> str: ...


class HfApiLike(Protocol):
    """Only the HfApi methods this adapter calls. SDK return objects stay opaque."""

    def create_repo(
        self, *, repo_id: str, repo_type: str, private: bool, exist_ok: bool
    ) -> object: ...
    def repo_info(self, *, repo_id: str, repo_type: str) -> HfRepoInfoLike: ...
    def create_branch(
        self, *, repo_id: str, repo_type: str, branch: str, exist_ok: bool
    ) -> object: ...
    def upload_folder(
        self, *, repo_id: str, repo_type: str, revision: str, folder_path: str, commit_message: str
    ) -> HfCommitInfoLike: ...
    def create_commit(
        self,
        *,
        repo_id: str,
        repo_type: str,
        parent_commit: str | None,
        operations: list[object],
        commit_message: str,
    ) -> HfCommitInfoLike: ...


class HuggingFaceAdapter:
    def __init__(self, token: str | None, client: HfApiLike | None = None) -> None:
        # Explicit token=False prevents fallback to another user's cached credentials.
        self.token: str | bool = token or False
        self.client: HfApiLike = client if client is not None else HfApi(token=self.token)

    def _private(
        self, repo: str, repo_type: Literal["model", "dataset"], create: bool
    ) -> HfRepoInfoLike:
        if not repo.startswith("guidelet/") or repo.count("/") != 1:
            raise ValueError("Only guidelet/<name> repos are allowed")
        if create:
            self.client.create_repo(repo_id=repo, repo_type=repo_type, private=True, exist_ok=True)
        info = self.client.repo_info(repo_id=repo, repo_type=repo_type)
        if not info.private:
            raise ValueError("Refusing access to an existing public repo")
        return info

    def publish(
        self, folder: Path, repo: str, repo_type: Literal["model", "dataset"], branch: str
    ) -> Publication:
        self._private(repo, repo_type, True)
        self.client.create_branch(repo_id=repo, repo_type=repo_type, branch=branch, exist_ok=False)
        commit = self.client.upload_folder(
            repo_id=repo,
            repo_type=repo_type,
            revision=branch,
            folder_path=str(folder),
            commit_message=f"Immutable {branch}",
        )
        prefix = "datasets/" if repo_type == "dataset" else ""
        revision = str(commit.oid)
        return Publication(revision, f"https://huggingface.co/{prefix}{repo}/tree/{revision}")

    def sync_branch(
        self, folder: Path, repo: str, repo_type: Literal["model", "dataset"], branch: str
    ) -> Publication:
        self._private(repo, repo_type, True)
        self.client.create_branch(repo_id=repo, repo_type=repo_type, branch=branch, exist_ok=True)
        commit = self.client.upload_folder(
            repo_id=repo,
            repo_type=repo_type,
            revision=branch,
            folder_path=str(folder),
            commit_message=f"Sync {branch}",
        )
        prefix = "datasets/" if repo_type == "dataset" else ""
        revision = str(commit.oid)
        return Publication(revision, f"https://huggingface.co/{prefix}{repo}/tree/{revision}")

    def snapshot(self, repo: str, revision: str) -> Path:
        return Path(
            snapshot_download(
                repo_id=repo, repo_type="dataset", revision=revision, token=self.token
            )
        )

    def read_records(self, repo: str) -> HubSnapshot:
        try:
            info = self._private(repo, "dataset", False)
        except RepositoryNotFoundError:
            return HubSnapshot({}, None)
        revision = str(info.sha) if info.sha else None
        if revision is None:
            return HubSnapshot({}, None)
        try:
            path = Path(
                hf_hub_download(
                    repo_id=repo,
                    repo_type="dataset",
                    filename="tracking.csv",
                    revision=revision,
                    token=self.token,
                )
            )
        except EntryNotFoundError:
            return HubSnapshot({}, revision)
        return HubSnapshot(parse_csv(path.read_text(encoding="utf-8")), revision)

    def write_records(
        self, repo: str, records: dict[str, Json], expected_revision: str | None
    ) -> Publication:
        info = self._private(repo, "dataset", True)
        current = str(info.sha) if info.sha else None
        if current != expected_revision:
            raise ConcurrentUpdate("HF tracking index changed before commit")
        content = records_csv(records).encode("utf-8")
        try:
            commit = self.client.create_commit(
                repo_id=repo,
                repo_type="dataset",
                parent_commit=expected_revision,
                operations=[
                    CommitOperationAdd(
                        path_in_repo="tracking.csv", path_or_fileobj=io.BytesIO(content)
                    )
                ],
                commit_message="Rebuild experiment run index (one row per run)",
            )
        except HfHubHTTPError as error:
            if error.response is not None and error.response.status_code in {409, 412}:
                raise ConcurrentUpdate("Concurrent HF index writer") from error
            raise
        revision = str(commit.oid)
        return Publication(
            revision, f"https://huggingface.co/datasets/{repo}/blob/{revision}/tracking.csv"
        )
