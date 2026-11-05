"""Schema validation, user split isolation and synthetic fixtures."""

from pathlib import Path

import numpy as np
import pandas as pd

from gx.ports import Json

REQUIRED = {
    "user_id",
    "problem_id",
    "ts",
    "language",
    "verdict_group",
    "attempt_no",
    "is_first_ac",
    "solved_before",
    "dt_prev_same_problem_s",
    "is_meaningful",
    "session_id",
    "problem_level",
    "split",
}


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.is_dir():
        parts = sorted(path.glob("part-*.parquet"))
        if not parts:
            raise ValueError(f"No part-*.parquet files in snapshot directory: {path}")
        frames = [pd.read_parquet(part) for part in parts]
        if any(not frame.dtypes.equals(frames[0].dtypes) for frame in frames[1:]):
            raise ValueError("Inconsistent schemas across snapshot parts")
        return pd.concat(frames, ignore_index=True)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError("Supported snapshot tables: .parquet or .csv")


def validate(attempts: pd.DataFrame, problems: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    missing = REQUIRED - set(attempts.columns)
    if missing:
        raise ValueError(f"Missing snapshot columns: {sorted(missing)}")
    if attempts.empty or attempts[["user_id", "problem_id", "ts", "split"]].isna().any().any():
        raise ValueError("Empty snapshot or null identity/time/split")
    if set(attempts["split"]) != {"train", "val", "test"}:
        raise ValueError("Snapshot must contain train/val/test")
    if attempts.groupby("user_id")["split"].nunique().max() != 1:
        raise ValueError("User leakage across splits")
    if not set(attempts.verdict_group) <= {"AC", "ERR", "TLE_MLE", "CE"}:
        raise ValueError("Unknown verdict_group")
    for column in ["is_meaningful", "solved_before", "is_first_ac"]:
        if attempts[column].isna().any() or not attempts[column].isin([True, False, 0, 1]).all():
            raise ValueError(f"{column} must contain booleans, not strings")
    if not {"problem_id", "difficulty"} <= set(problems.columns):
        raise ValueError(
            "problems table requires problem_id and difficulty; map source columns explicitly"
        )
    if problems.problem_id.duplicated().any():
        raise ValueError("Duplicate problem difficulty")
    if not set(attempts.problem_id) <= set(problems.problem_id):
        raise ValueError("Missing problem difficulties")
    if not np.isfinite(problems.difficulty.astype(float)).all():
        raise ValueError("Nonfinite difficulty")
    return attempts.copy(), problems.copy()


def prepare(attempts: pd.DataFrame, problems: pd.DataFrame) -> pd.DataFrame:
    attempts, problems = validate(attempts, problems)
    frame = attempts.merge(
        problems[["problem_id", "difficulty"]], on="problem_id", validate="many_to_one"
    )
    frame = frame.sort_values(["user_id", "problem_id", "ts", "attempt_no"], kind="stable")
    frame = frame[~frame.solved_before.astype(bool)].copy()
    # AC rows need not be meaningful: preserve their terminal outcomes.
    frame = frame[frame.is_meaningful.astype(bool) | frame.is_first_ac.astype(bool)].copy()
    frame["ac"] = (frame.verdict_group == "AC").astype(int)
    frame["failure"] = (frame.is_meaningful.astype(bool) & (frame.ac == 0)).astype(int)
    frame["prior_failures"] = (
        frame.groupby(["user_id", "problem_id"]).failure.cumsum() - frame.failure
    )
    if frame.empty:
        raise ValueError("No usable meaningful attempts or first AC outcomes")
    return frame


def synthetic(
    seed: int = 42, users: int = 90, problems_count: int = 12
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generated on demand. No CodeNet rows or actual snapshot are committed."""
    rng = np.random.default_rng(seed)
    problems = pd.DataFrame(
        {"problem_id": range(problems_count), "difficulty": np.linspace(-1.5, 1.5, problems_count)}
    )
    rows = []
    for user in range(users):
        split = "train" if user < users * 0.6 else "val" if user < users * 0.8 else "test"
        ability = rng.normal(0, 0.8)
        for problem in rng.choice(problems_count, size=6, replace=False):
            difficulty = float(problems.iloc[problem].difficulty)
            for attempt in range(1, 9):
                probability = 1 / (1 + np.exp(-(ability - difficulty + 0.35 * np.log(attempt))))
                ac = bool(rng.random() < probability)
                rows.append(
                    {
                        "user_id": f"u{user}",
                        "problem_id": int(problem),
                        "ts": pd.Timestamp("2026-01-01", tz="UTC")
                        + pd.Timedelta(seconds=user * 100000 + int(problem) * 1000 + attempt * 30),
                        "language": "Python",
                        "verdict_group": "AC" if ac else "ERR",
                        "attempt_no": attempt,
                        "is_first_ac": ac,
                        "solved_before": False,
                        "dt_prev_same_problem_s": 30.0 if attempt > 1 else np.nan,
                        "is_meaningful": not ac,
                        "session_id": f"u{user}-p{problem}",
                        "problem_level": "easy" if difficulty < 0 else "hard",
                        "split": split,
                    }
                )
                if ac:
                    break
    return pd.DataFrame(rows), problems


def describe_train(frame: pd.DataFrame, raw_attempts: pd.DataFrame | None = None) -> Json:
    if raw_attempts is None:
        train = frame[frame.split == "train"]
    else:
        train = raw_attempts[
            (raw_attempts.split == "train") & ~raw_attempts.solved_before.astype(bool)
        ].copy()
        train["ac"] = ((train.verdict_group == "AC") & train.is_first_ac.astype(bool)).astype(int)
        train["failure"] = (
            train.is_meaningful.astype(bool) & (train.verdict_group != "AC")
        ).astype(int)
    if train.empty:
        raise ValueError("No training data")
    sequences = (
        train.groupby(["user_id", "problem_id", "problem_level"], observed=True)
        .agg(meaningful_failures=("failure", "sum"), ac=("ac", "max"))
        .reset_index()
    )
    by_level: Json = {}
    for level, group in sequences.groupby("problem_level", observed=True):
        solved = group.loc[group.ac == 1, "meaningful_failures"]
        by_level[str(level)] = {
            "n_sequences": len(group),
            "dropout_observed": float(1 - group.ac.mean()),
            "meaningful_to_ac_distribution": {
                str(k): int(v) for k, v in solved.value_counts().sort_index().items()
            },
            "meaningful_to_ac_mean": float(solved.mean()) if len(solved) else None,
        }
    intervals = train.dt_prev_same_problem_s.dropna().astype(float)
    return {
        "train_rows": len(train),
        "train_users": int(train.user_id.nunique()),
        "by_problem_level": by_level,
        "inter_attempt_seconds": {
            str(q): float(intervals.quantile(q)) if len(intervals) else None
            for q in [0.25, 0.5, 0.75, 0.95]
        },
    }
