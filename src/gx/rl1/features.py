"""Causal feature extraction for extended Performance Factors Analysis (PFA).

Timestamp tie-breaking rule (pre-registered for Stage 2):
- Cross-problem prior successes ``s`` and cross-problem prior meaningful failures
  ``f_cross`` only count events with strictly smaller timestamps (``ts < ts_current``).
  Events on different problems sharing the exact same ``ts`` are excluded from each
  other's ``s`` and ``f_cross``.
- Within-problem prior meaningful failures ``f_within`` preserves ``prepare()``'s
  existing ``prior_failures`` column (ordered stably by ``user_id``, ``problem_id``,
  ``ts``, ``attempt_no``).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from gx.ports import Json

REQUIRED_PFA_COLUMNS: frozenset[str] = frozenset(
    {"user_id", "problem_id", "ts", "ac", "failure", "prior_failures"}
)


@dataclass(frozen=True)
class SameTsTieSummary:
    """Counts rows affected by exact timestamp ties across distinct problems."""

    total_rows: int
    rows_with_same_ts_other_problem: int
    share: float

    def to_dict(self) -> Json:
        return {
            "total_rows": self.total_rows,
            "rows_with_same_ts_other_problem": self.rows_with_same_ts_other_problem,
            "share": self.share,
        }


@dataclass(frozen=True)
class PfaFeatures:
    """Strictly causal PFA count arrays aligned with input ``frame`` rows."""

    prior_cross_successes: NDArray[np.float64]
    prior_cross_failures: NDArray[np.float64]
    prior_within_failures: NDArray[np.float64]
    ties: SameTsTieSummary


def _timestamps_ns(series: pd.Series) -> NDArray[np.int64]:
    """Convert timestamp series to UTC integer nanoseconds cleanly across pandas units."""
    parsed = pd.to_datetime(series, utc=True, errors="raise")
    if parsed.isna().any():
        raise ValueError(
            "Timestamp column contains missing values; cannot compute causal PFA features"
        )
    return np.asarray(parsed.dt.as_unit("ns").astype("int64"), dtype=np.int64)


def _validate_pfa_input(frame: pd.DataFrame) -> None:
    if frame.empty:
        raise ValueError("Cannot compute PFA features on an empty DataFrame")
    missing = REQUIRED_PFA_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(
            "Frame must be processed by prepare() before PFA feature extraction; "
            f"missing columns: {sorted(missing)}"
        )


def _build_pfa_work_frame(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "_user": frame["user_id"].astype(str).to_numpy(),
            "_problem": frame["problem_id"].astype(str).to_numpy(),
            "_ts": _timestamps_ns(frame["ts"]),
            "_ac": frame["ac"].to_numpy(dtype=np.int64),
            "_failure": frame["failure"].to_numpy(dtype=np.int64),
        }
    )


def _user_ts_history(work: pd.DataFrame) -> pd.DataFrame:
    # Deduplicate AC per (user, problem) at its earliest AC timestamp so `s`
    # always counts distinct solved problems strictly before current `ts`.
    user_ts = work.groupby(["_user", "_ts"], sort=True).agg(
        fails_at_ts=("_failure", "sum"),
        events_at_ts=("_ac", "size"),
    )
    ac_rows = work[work["_ac"] == 1]
    if ac_rows.empty:
        user_ts["acs_at_ts"] = np.int64(0)
    else:
        first_ac = ac_rows.groupby(["_user", "_problem"], sort=False, as_index=False)["_ts"].min()
        first_ac["_new_ac"] = np.int64(1)
        ac_counts = first_ac.groupby(["_user", "_ts"], sort=False)["_new_ac"].sum()
        user_ts["acs_at_ts"] = ac_counts.reindex(user_ts.index, fill_value=0).to_numpy(
            dtype=np.int64
        )
    user_ts["cum_ac_before"] = (
        user_ts.groupby(level=0, sort=False)["acs_at_ts"].cumsum() - user_ts["acs_at_ts"]
    )
    user_ts["cum_fail_before"] = (
        user_ts.groupby(level=0, sort=False)["fails_at_ts"].cumsum() - user_ts["fails_at_ts"]
    )
    return user_ts


def _problem_ts_history(work: pd.DataFrame) -> pd.DataFrame:
    prob_ts = work.groupby(["_user", "_problem", "_ts"], sort=True).agg(
        prob_fails_at_ts=("_failure", "sum"),
        prob_events_at_ts=("_ac", "size"),
    )
    prob_ts["cum_prob_fail_before"] = (
        prob_ts.groupby(level=[0, 1], sort=False)["prob_fails_at_ts"].cumsum()
        - prob_ts["prob_fails_at_ts"]
    )
    return prob_ts


def _same_ts_tie_summary(
    events_at_ts: NDArray[np.int64],
    prob_events_at_ts: NDArray[np.int64],
    total_rows: int,
) -> SameTsTieSummary:
    n_tied_rows = int(np.sum((events_at_ts - prob_events_at_ts) > 0))
    return SameTsTieSummary(
        total_rows=total_rows,
        rows_with_same_ts_other_problem=n_tied_rows,
        share=float(n_tied_rows / total_rows),
    )


def compute_pfa_features(frame: pd.DataFrame) -> PfaFeatures:
    """Compute strictly causal PFA counts (s, f_cross, f_within) and same-ts tie counts."""
    _validate_pfa_input(frame)
    work = _build_pfa_work_frame(frame)
    user_ts = _user_ts_history(work)
    prob_ts = _problem_ts_history(work)

    user_keys = pd.MultiIndex.from_arrays([work["_user"], work["_ts"]])
    prob_keys = pd.MultiIndex.from_arrays([work["_user"], work["_problem"], work["_ts"]])

    s_arr = user_ts["cum_ac_before"].reindex(user_keys).to_numpy(dtype=np.float64)
    total_fail_before = user_ts["cum_fail_before"].reindex(user_keys).to_numpy(dtype=np.float64)
    same_prob_fail_before = (
        prob_ts["cum_prob_fail_before"].reindex(prob_keys).to_numpy(dtype=np.float64)
    )
    ties = _same_ts_tie_summary(
        user_ts["events_at_ts"].reindex(user_keys).to_numpy(dtype=np.int64),
        prob_ts["prob_events_at_ts"].reindex(prob_keys).to_numpy(dtype=np.int64),
        len(work),
    )
    return PfaFeatures(
        prior_cross_successes=s_arr,
        prior_cross_failures=total_fail_before - same_prob_fail_before,
        prior_within_failures=frame["prior_failures"].to_numpy(dtype=np.float64),
        ties=ties,
    )


def summarize_same_ts_ties(frame: pd.DataFrame) -> SameTsTieSummary:
    """Count rows having at least one event on another problem at the identical ``ts``."""
    return compute_pfa_features(frame).ties


def _ordered_pfa_positions(frame: pd.DataFrame) -> pd.DataFrame:
    attempt_col = (
        frame["attempt_no"].to_numpy(dtype=np.int64)
        if "attempt_no" in frame.columns
        else np.zeros(len(frame), dtype=np.int64)
    )
    return pd.DataFrame(
        {
            "_user": frame["user_id"].astype(str).to_numpy(),
            "_ts": _timestamps_ns(frame["ts"]),
            "_attempt": attempt_col,
            "_problem": frame["problem_id"].astype(str).to_numpy(),
            "_pos": np.arange(len(frame), dtype=np.int64),
        }
    ).sort_values(["_user", "_ts", "_attempt", "_problem"], kind="stable")


def terminal_pfa_state_by_user(frame: pd.DataFrame) -> dict[str, tuple[int, int]]:
    """Return each user's (s, f_cross) at their chronologically last event using strict ts < ts."""
    pfa = compute_pfa_features(frame)
    order_frame = _ordered_pfa_positions(frame)
    last_rows = order_frame.groupby("_user", sort=True)["_pos"].last()
    return {
        str(user): (
            int(pfa.prior_cross_successes[int(pos)]),
            int(pfa.prior_cross_failures[int(pos)]),
        )
        for user, pos in last_rows.items()
    }


def first_problem_row_mask(frame: pd.DataFrame) -> NDArray[np.bool_]:
    """Select each user's chronologically first problem rows where causal (s, f_cross) == (0, 0)."""
    pfa = compute_pfa_features(frame)
    order_frame = _ordered_pfa_positions(frame)
    first_problem_by_user = order_frame.groupby("_user", sort=True)["_problem"].first()
    users = frame["user_id"].astype(str)
    problems = frame["problem_id"].astype(str)
    mapped_first = users.map(first_problem_by_user)
    mask: NDArray[np.bool_] = np.asarray(
        (problems == mapped_first)
        & (pfa.prior_cross_successes == 0)
        & (pfa.prior_cross_failures == 0),
        dtype=bool,
    )
    if {"solved_before", "is_meaningful", "is_first_ac"} <= set(frame.columns):
        row_valid = np.asarray(
            (~frame["solved_before"].to_numpy(dtype=bool))
            & (
                frame["is_meaningful"].to_numpy(dtype=bool)
                | frame["is_first_ac"].to_numpy(dtype=bool)
            ),
            dtype=bool,
        )
        mask = np.asarray(mask & row_valid, dtype=bool)
    return mask
