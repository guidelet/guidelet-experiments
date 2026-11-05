"""Exercise the deployment's exact bundle/fetch commands with real Git repositories."""

import os
import subprocess

import pytest


def git(directory, *arguments, check=True):
    return subprocess.run(
        ["git", *arguments],
        cwd=directory,
        env={
            **os.environ,
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_TERMINAL_PROMPT": "0",
            "LC_ALL": "C",
        },
        text=True,
        capture_output=True,
        check=check,
    )


@pytest.mark.parametrize("shallow", [True, False], ids=["shallow-missing-parent", "full-history"])
def test_bundle_fetch_into_empty_repository(tmp_path, shallow):
    source = tmp_path / "source"
    source.mkdir()
    git(source, "init", "--initial-branch=main")
    for content in ["parent\n", "child\n"]:
        (source / "file.txt").write_text(content, encoding="utf-8")
        git(source, "add", "file.txt")
        git(
            source,
            "-c",
            "user.name=Bundle Test",
            "-c",
            "user.email=bundle-test@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-m",
            content.strip(),
        )
    parent = git(source, "rev-parse", "HEAD^").stdout.strip()
    commit = git(source, "rev-parse", "HEAD").stdout.strip()
    checkout = tmp_path / "checkout"
    depth = ["--depth", "1"] if shallow else []
    # file:// forces the transport protocol: local-path clones ignore --depth.
    git(tmp_path, "clone", *depth, source.as_uri(), str(checkout))
    assert (
        git(checkout, "rev-parse", "--is-shallow-repository").stdout.strip() == str(shallow).lower()
    )
    bundle = tmp_path / "deploy.bundle"
    git(checkout, "bundle", "create", str(bundle), "HEAD")
    git(checkout, "bundle", "verify", str(bundle))
    target = tmp_path / "empty-target"
    target.mkdir()
    git(target, "init", "--initial-branch=main")
    fetched = git(target, "fetch", str(bundle), "HEAD", check=False)
    if shallow:
        assert fetched.returncode != 0, "Shallow bundle unexpectedly included the missing parent"
        assert parent in fetched.stderr
        assert "did not send all necessary objects" in fetched.stderr
    else:
        assert fetched.returncode == 0, fetched.stderr
        assert git(target, "rev-parse", "FETCH_HEAD").stdout.strip() == commit
        git(target, "cat-file", "-e", f"{parent}^{{commit}}")
        git(target, "fsck", "--full", "--no-reflogs")
