"""Small generated Parquet fixtures with the actual VPS Arrow schemas; no source data."""

import io
import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError

from gx.config import Dataset, DifficultySpec, SnapshotUploadConfig
from gx.data import make_manifest, materialize, sha256_file, verify_manifest
from gx.rl1.data import read_table, validate
from gx.rl1.difficulty import TrainFirstAttemptBeta, default_difficulty_registry
from gx.rl1.upload import upload_snapshot
from tests.fakes import FakeHub

EVENT_SCHEMA = pa.schema(
    [
        ("submission_id", pa.string()),
        ("user_id", pa.string()),
        ("problem_id", pa.string()),
        ("ts", pa.timestamp("us", tz="UTC")),
        ("language", pa.string()),
        ("verdict", pa.string()),
        ("verdict_group", pa.string()),
        ("passed", pa.int32()),
        ("total", pa.int32()),
        ("cpu_ms", pa.int32()),
        ("mem_kb", pa.int32()),
        ("code_bytes", pa.int32()),
        ("code_hash", pa.string()),
        ("attempt_no", pa.int64()),
        ("is_first_ac", pa.bool_()),
        ("solved_before", pa.bool_()),
        ("dt_prev_same_problem_s", pa.int64()),
        ("dt_prev_any_s", pa.int64()),
        ("is_meaningful", pa.bool_()),
        ("session_id", pa.float64()),
        ("problem_level", pa.string()),
        ("split", pa.string()),
    ]
)
PROBLEM_SCHEMA = pa.schema(
    [
        ("problem_id", pa.string()),
        ("name", pa.string()),
        ("time_limit", pa.string()),
        ("memory_limit", pa.string()),
        ("rating", pa.string()),
        ("user_count", pa.int64()),
        ("submission_count", pa.int64()),
        ("first_ac_rate", pa.float64()),
    ]
)


@pytest.fixture
def snapshot(tmp_path):
    # Input order and timestamps deliberately disagree with minimum attempt_no.
    specs = [
        ("u0", "p0", 2, "AC", "train"),
        ("u0", "p0", 1, "ERR", "train"),
        ("u1", "p0", 1, "CE", "train"),
        ("u2", "p0", 1, "AC", "train"),
        ("u0", "p1", 1, "AC", "train"),
        ("u3", "p0", 1, "AC", "val"),
        ("u4", "p2", 1, "ERR", "test"),
    ]
    rows = []
    for index, (user, problem, attempt, verdict, split) in enumerate(specs):
        rows.append(
            {
                "submission_id": f"s{index}",
                "user_id": user,
                "problem_id": problem,
                "ts": pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(seconds=index),
                "language": "PYTHON",
                "verdict": verdict,
                "verdict_group": verdict,
                "passed": None,
                "total": None,
                "cpu_ms": 1,
                "mem_kb": 1,
                "code_bytes": 10,
                "code_hash": "fake",
                "attempt_no": attempt,
                "is_first_ac": verdict == "AC",
                "solved_before": False,
                "dt_prev_same_problem_s": None,
                "dt_prev_any_s": None,
                "is_meaningful": False,
                "session_id": 1.0,
                "problem_level": "unused",
                "split": split,
            }
        )
    events = pa.Table.from_pylist(rows, schema=EVENT_SCHEMA)
    problems = pa.Table.from_pylist(
        [
            {
                "problem_id": f"p{i}",
                "name": None,
                "time_limit": None,
                "memory_limit": None,
                "rating": None,
                "user_count": 0,
                "submission_count": 0,
                "first_ac_rate": None,
            }
            for i in range(4)
        ],
        schema=PROBLEM_SCHEMA,
    )
    (tmp_path / "events").mkdir()
    # Two parts exercise concatenation and first-attempt grouping across files.
    pq.write_table(events.slice(0, 1), tmp_path / "events/part-00000.parquet")
    pq.write_table(events.slice(1), tmp_path / "events/part-00001.parquet")
    pq.write_table(problems, tmp_path / "problems.parquet")
    frame = events.to_pandas()
    groups = frame.groupby(["split", "language", "verdict_group"]).size().reset_index(name="rows")
    manifest = {
        "snapshot_version": "v1",
        "git_sha": "a" * 40,
        "counts": {
            "events": len(frame),
            "by_split_language_verdict_group": groups.to_dict("records"),
        },
        "reconciliation": {
            "equal": True,
            "source": len(frame),
            "snapshot": len(frame),
            "excluded": 0,
        },
        "outputs": [
            {
                "path": p.relative_to(tmp_path).as_posix(),
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
            for p in sorted(tmp_path.rglob("*.parquet"))
        ],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return tmp_path, frame, problems.to_pandas(), manifest


def test_difficulty_train_first_attempt_and_prior(snapshot):
    _, events, problems, _ = snapshot
    result = TrainFirstAttemptBeta().estimate(events, problems)
    derived = result.problems.set_index("problem_id")
    assert derived.loc["p0", "difficulty"] == pytest.approx(3 / 5)
    assert derived.loc["p1", "difficulty"] == pytest.approx(1 / 3)
    assert derived.loc["p2", "difficulty"] == derived.loc["p3", "difficulty"] == 0.5
    assert derived.difficulty_imputed.to_dict() == {
        "p0": False,
        "p1": False,
        "p2": True,
        "p3": True,
    }
    assert result.metadata["imputed_problems"] == 2
    assert result.metadata["train_pairs"] == 4
    assert "difficulty" not in problems
    custom = TrainFirstAttemptBeta(alpha=2, beta=3).estimate(events, problems).problems
    assert custom.loc[custom.problem_id == "p2", "difficulty"].item() == 0.4


def test_difficulty_excludes_held_out_and_is_deterministic(snapshot):
    _, events, problems, _ = snapshot
    estimator = TrainFirstAttemptBeta()
    expected = estimator.estimate(events, problems)
    changed = events.copy()
    changed.loc[changed.split != "train", "verdict_group"] = "CE"
    changed.loc[changed.split != "train", "attempt_no"] = -100
    changed = pd.concat([changed, changed[changed.split == "val"]] * 3, ignore_index=True)
    # Repeating train rows would be ambiguous: only duplicate held-out rows.
    changed = pd.concat([events[events.split == "train"], changed[changed.split != "train"]])
    problems = problems.assign(
        rating="ignored", first_ac_rate=1.0, difficulty=0.99, difficulty_imputed=False
    )
    actual = estimator.estimate(changed.sample(frac=1, random_state=4), problems)
    columns = ["difficulty", "difficulty_imputed", "difficulty_n_pairs", "difficulty_n_fail_first"]
    pd.testing.assert_frame_equal(expected.problems[columns], actual.problems[columns])
    assert expected.metadata == actual.metadata
    pd.testing.assert_frame_equal(
        expected.problems, estimator.estimate(events, snapshot[2]).problems
    )


def test_difficulty_rejects_ambiguous_first_attempt(snapshot):
    _, events, problems, _ = snapshot
    duplicate = events[
        (events.user_id == "u0") & (events.problem_id == "p0") & (events.attempt_no == 1)
    ]
    with pytest.raises(ValueError, match="Ambiguous first"):
        TrainFirstAttemptBeta().estimate(pd.concat([events, duplicate]), problems)


def test_real_schema_upload_derives_and_freezes_without_source_mutation(snapshot, tmp_path):
    root, events, _, source_manifest = snapshot
    before = make_manifest(root)
    source_manifest_bytes = (root / "manifest.json").read_bytes()
    hub = FakeHub()
    estimator = default_difficulty_registry().create(DifficultySpec())
    revision, _ = upload_snapshot(
        root, settings=SnapshotUploadConfig(), hub=hub, estimator=estimator
    )
    assert revision == "b" * 40
    assert make_manifest(root) == before
    assert (root / "manifest.json").read_bytes() == source_manifest_bytes
    frozen = json.loads(hub.files["manifest.json"])
    assert json.loads(hub.files["snapshot_counts.json"]) == source_manifest
    metadata = frozen["metadata"]
    assert metadata["difficulty"]["formula"] == "(n_fail_first + alpha) / (n_pairs + alpha + beta)"
    assert metadata["difficulty"]["alpha"] == metadata["difficulty"]["beta"] == 1
    assert metadata["difficulty"]["imputed_problems"] == 2
    assert metadata["row_counts"]["by_split"] == {"train": 5, "val": 1, "test": 1}
    derived = pd.read_parquet(io.BytesIO(hub.files["problems.parquet"]))
    validate(events, derived)
    assert derived.difficulty_imputed.sum() == 2
    # Verify metadata-bearing manifest through the same materialization used by RL-1.
    downloaded = tmp_path / "download"
    downloaded.mkdir()
    for name, content in hub.files.items():
        output = downloaded / name
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(content)
    verify_manifest(downloaded, frozen)
    hub.snapshot_path = downloaded
    path, _ = materialize(
        Dataset(source="hf", repo="guidelet/rl1-snapshot-v1", revision=revision), hub
    )
    assert len(read_table(path / "events")) == 7
    # Metadata itself participates in the digest.
    frozen["metadata"]["difficulty"]["alpha"] = 999
    (downloaded / "manifest.json").write_text(json.dumps(frozen))
    with pytest.raises(ValueError, match="frozen manifest"):
        materialize(Dataset(source="hf", repo="guidelet/rl1-snapshot-v1", revision=revision), hub)


@pytest.mark.parametrize(
    "damage", ["split_counts", "hash", "bytes", "missing_part", "unlisted_part"]
)
def test_real_manifest_fails_before_network(snapshot, damage):
    root, _, _, manifest = snapshot
    if damage == "split_counts":
        # Same total, wrong split: comparing just the grand total would miss this.
        group = manifest["counts"]["by_split_language_verdict_group"]
        group[0]["rows"] += 1
        group[-1]["rows"] -= 1
    elif damage == "hash":
        manifest["outputs"][0]["sha256"] = "0" * 64
    elif damage == "bytes":
        manifest["outputs"][0]["bytes"] += 1
    elif damage == "missing_part":
        (root / "events/part-00001.parquet").unlink()
    else:
        (root / "events/part-00002.parquet").write_bytes(
            (root / "events/part-00000.parquet").read_bytes()
        )
    (root / "manifest.json").write_text(json.dumps(manifest))
    hub = FakeHub()
    estimator = default_difficulty_registry().create(DifficultySpec())
    with pytest.raises(ValueError, match="mismatch|match selected"):
        upload_snapshot(root, settings=SnapshotUploadConfig(), hub=hub, estimator=estimator)
    assert not hub.publications


def test_configured_mapping_is_saved_for_loader(snapshot):
    root, events, _, manifest = snapshot
    for path in sorted((root / "events").glob("*.parquet")):
        pd.read_parquet(path).rename(columns={"user_id": "source_user"}).to_parquet(
            path, index=False
        )
    for output in manifest["outputs"]:
        path = root / output["path"]
        output.update(bytes=path.stat().st_size, sha256=sha256_file(path))
    (root / "manifest.json").write_text(json.dumps(manifest))
    hub = FakeHub()
    estimator = default_difficulty_registry().create(DifficultySpec())
    upload_snapshot(
        root,
        settings=SnapshotUploadConfig(attempt_columns={"source_user": "user_id"}),
        hub=hub,
        estimator=estimator,
    )
    uploaded = pd.concat(
        [
            pd.read_parquet(io.BytesIO(hub.files[name]))
            for name in sorted(hub.files)
            if name.startswith("events/")
        ],
        ignore_index=True,
    )
    assert len(uploaded) == len(events)
    assert uploaded.user_id.tolist() == events.user_id.tolist()
    assert "source_user" not in uploaded


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_invalid_beta_prior(value):
    with pytest.raises(ValidationError):
        DifficultySpec(alpha=value)
    with pytest.raises(ValidationError):
        DifficultySpec(beta=value)


def test_difficulty_registry_unknown_fails():
    with pytest.raises(ValueError, match="Unknown difficulty"):
        default_difficulty_registry().create(DifficultySpec(name="missing"))


def test_directory_rejects_empty_or_inconsistent_schema(tmp_path):
    with pytest.raises(ValueError, match="No part-"):
        read_table(tmp_path)
    pd.DataFrame({"a": [1]}).to_parquet(tmp_path / "part-0.parquet")
    pd.DataFrame({"b": [1]}).to_parquet(tmp_path / "part-1.parquet")
    with pytest.raises(ValueError, match="Inconsistent schemas"):
        read_table(tmp_path)
