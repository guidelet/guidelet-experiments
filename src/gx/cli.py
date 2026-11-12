import argparse
import json
from pathlib import Path

from gx.composition import wire_freeze, wire_push
from gx.data import make_manifest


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
    revision, url = wire_freeze(Path(args.folder), args.repo)
    print(f"revision={revision}\nurl={url}")


def push_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_directory")
    args = parser.parse_args()
    print(wire_push(Path(args.run_directory)))
