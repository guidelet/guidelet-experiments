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


def compute_pfa_features(frame: pd.DataFrame) -> PfaFeatures:
    """Compute strictly causal PFA counts (s, f_cross, f_within) and same-ts tie counts.

    Parameters
    ----------
    frame:
        DataFrame already processed by ``gx.rl1.data.prepare``.

    Returns
    -------
    PfaFeatures:
        Arrays aligned row-for-row with ``frame`` plus same-timestamp cross-problem tie counts.

    Raises
    ------
    ValueError:
        If ``frame`` is empty, missing ``prepare()`` columns, or has invalid timestamps.
    """
    _validate_pfa_input(frame)
    ts_ns = _timestamps_ns(frame["ts"])
    users = frame["user_id"].astype(str).to_numpy()
    problems = frame["problem_id"].astype(str).to_numpy()
    ac = frame["ac"].to_numpy(dtype=np.int64)
    failure = frame["failure"].to_numpy(dtype=np.int64)
    f_within = frame["prior_failures"].to_numpy(dtype=np.float64)

    work = pd.DataFrame(
        {
            "_user": users,
            "_problem": problems,
            "_ts": ts_ns,
            "_ac": ac,
            "_failure": failure,
        }
    )

    # Deduplicate AC per (user, problem) at its earliest AC timestamp so `s`
    # always counts distinct solved problems strictly before current `ts`.
    ac_rows = work[work["_ac"] == 1]
    if ac_rows.empty:
        ac_counts = pd.Series(
            dtype=np.int64,
            index=pd.MultiIndex.from_arrays([[], []], names=["_user", "_ts"]),
        )
    else:
        first_ac = ac_rows.groupby(["_user", "_problem"], sort=False, as_index=False)["_ts"].min()
        first_ac["_new_ac"] = np.int64(1)
        ac_counts = first_ac.groupby(["_user", "_ts"], sort=False)["_new_ac"].sum()

    user_ts = work.groupby(["_user", "_ts"], sort=True).agg(
        fails_at_ts=("_failure", "sum"),
        events_at_ts=("_ac", "size"),
    )
    user_ts["acs_at_ts"] = ac_counts.reindex(user_ts.index, fill_value=0).to_numpy(dtype=np.int64)
    user_ts["cum_ac_before"] = (
        user_ts.groupby(level=0, sort=False)["acs_at_ts"].cumsum() - user_ts["acs_at_ts"]
    )
    user_ts["cum_fail_before"] = (
        user_ts.groupby(level=0, sort=False)["fails_at_ts"].cumsum() - user_ts["fails_at_ts"]
    )

    prob_ts = work.groupby(["_user", "_problem", "_ts"], sort=True).agg(
        prob_fails_at_ts=("_failure", "sum"),
        prob_events_at_ts=("_ac", "size"),
    )
    prob_ts["cum_prob_fail_before"] = (
        prob_ts.groupby(level=[0, 1], sort=False)["prob_fails_at_ts"].cumsum()
        - prob_ts["prob_fails_at_ts"]
    )

    user_keys = pd.MultiIndex.from_arrays([work["_user"], work["_ts"]])
    prob_keys = pd.MultiIndex.from_arrays([work["_user"], work["_problem"], work["_ts"]])

    s_arr = user_ts["cum_ac_before"].reindex(user_keys).to_numpy(dtype=np.float64)
    total_fail_before = user_ts["cum_fail_before"].reindex(user_keys).to_numpy(dtype=np.float64)
    same_prob_fail_before = (
        prob_ts["cum_prob_fail_before"].reindex(prob_keys).to_numpy(dtype=np.float64)
    )
    f_cross_arr = total_fail_before - same_prob_fail_before

    events_at_ts = user_ts["events_at_ts"].reindex(user_keys).to_numpy(dtype=np.int64)
    prob_events_at_ts = prob_ts["prob_events_at_ts"].reindex(prob_keys).to_numpy(dtype=np.int64)
    n_tied_rows = int(np.sum((events_at_ts - prob_events_at_ts) > 0))
    total_rows = len(work)
    ties = SameTsTieSummary(
        total_rows=total_rows,
        rows_with_same_ts_other_problem=n_tied_rows,
        share=float(n_tied_rows / total_rows),
    )
    return PfaFeatures(
        prior_cross_successes=s_arr,
        prior_cross_failures=f_cross_arr,
        prior_within_failures=f_within,
        ties=ties,
    )


def summarize_same_ts_ties(frame: pd.DataFrame) -> SameTsTieSummary:
    """Count rows having at least one event on another problem at the identical ``ts``."""
    return compute_pfa_features(frame).ties
