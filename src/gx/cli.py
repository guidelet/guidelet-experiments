import argparse
import json
from pathlib import Path

from gx.composition import default_hub, default_store
from gx.data import make_manifest
from gx.hub import freeze_dataset, push_model, run_repo_name


def manifest_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with Path(args.output).open("x", encoding="utf-8") as stream:
        json.dump(make_manifest(args.folder), stream, indent=2)


def freeze_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--repo", required=True)
    args = parser.parse_args()
    revision, url = freeze_dataset(Path(args.folder), args.repo, default_hub())
    print(f"revision={revision}\nurl={url}")


def push_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_directory")
    args = parser.parse_args()
    root = Path(args.run_directory)
    meta = json.loads((root / "run_meta.json").read_text("utf-8"))
    metrics = json.loads((root / "metrics.json").read_text("utf-8"))
    config = meta["config"]
    repo = run_repo_name(str(config["module"]), str(config["name"]))
    revision, url = push_model(
        root / "artifact", repo, meta["mlflow_run_id"], meta, metrics, default_hub()
    )
    default_store().tag(meta["mlflow_run_id"], "hf_url", url)
    with (root / "hub.json").open("x", encoding="utf-8") as stream:
        json.dump({"revision": revision, "url": url}, stream)
    print(url)
