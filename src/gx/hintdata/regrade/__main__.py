"""Run the M2 regrading batch."""

import argparse
import hashlib
import json
import signal
import subprocess
from pathlib import Path
from types import FrameType

import yaml

from gx.composition import compose_hintdata
from gx.hintdata.regrade import RunSettings
from gx.hintdata.regrade.configuration import Config


def _eval_ids(path: Path, sha: str, collection: str, field: str) -> set[str]:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"Eval SHA-256 mismatch: {path}")
    rows = json.loads(data)[collection]
    ids = {row[field] for row in rows}
    if not ids or any(not isinstance(value, str) or not value for value in ids):
        raise ValueError(f"Empty or invalid eval problem IDs in {path}")
    return ids


def _load_eval(config: Config) -> dict[str, set[str]]:
    metadata = json.loads(config.input_manifest.read_bytes())["inputs"]
    files = config.eval_files
    return {
        "eval-hint-v1": _eval_ids(files.hint, metadata["eval_hint"]["sha256"], "selection", "id"),
        "eval-codegen-v1": _eval_ids(
            files.codegen, metadata["eval_codegen"]["sha256"], "selection", "id"
        ),
        "eval-50": _eval_ids(
            files.eval_50, metadata["eval_50"]["sha256"], "problems", "problem_id"
        ),
    }


def _pause(_signum: int, _frame: FrameType | None) -> None:
    raise KeyboardInterrupt("Regrading stopped by SIGTERM")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--smoke", action="store_true", help="Attempt only the first 20 queue entries"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--concurrency", type=int, choices=(1, 2, 4))
    args = parser.parse_args()
    if args.smoke and args.output is None:
        parser.error("--smoke requires a dedicated --output")
    raw = yaml.safe_load(args.config.read_bytes())
    if args.output is not None:
        raw["output"] = args.output
    if args.concurrency is not None:
        raw["concurrency"] = args.concurrency
    config = Config.model_validate(raw)
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    job, store = compose_hintdata(config)
    settings = RunSettings(
        config.selection,
        config.open_r1_revision,
        config.concurrency,
        git_sha,
        config.judge.url.host or "",
        max_attempted=20 if args.smoke else None,
        batch=config.batch,
    )
    signal.signal(signal.SIGTERM, _pause)
    with store.lock():
        report = job.run(
            settings,
            lambda: _load_eval(config),
            {
                **config.model_dump(mode="json", exclude_unset=True),
                "max_attempted": settings.max_attempted,
            },
        )
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
