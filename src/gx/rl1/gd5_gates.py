"""Two-phase val->test freeze file with SHA-256 and pre-registered R5.5 deployment gate."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from gx.ports import Json

SIMPLICITY_RANK: dict[str, int] = {
    "threshold": 0,
    "linucb": 1,
    "q-ext-const": 2,
    "q-ext-decay": 3,
}


@dataclass(frozen=True)
class ValCandidateSummary:
    """Summary of one candidate policy evaluated on RL-val (pfa-main scale 1, pi_deploy)."""

    policy_name: str
    method: str
    feature_schema: str
    params: Json
    val_deploy_obj_mean: float
    val_deploy_obj_sd: float
    val_raw_obj_mean: float


def _scale_key(scale: float | str) -> str:
    if isinstance(scale, bool):
        raise TypeError(f"Scale cannot be bool: {scale!r}")
    val = float(scale)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"Scale must be finite and >= 0, got {scale!r}")
    if val == 0.0:
        return "0"
    return f"{val:.6g}"


def _canonicalize_val_seed_delta_sd_by_scale(
    raw: Mapping[float | str, float] | Mapping[str, float] | Mapping[float, float],
) -> dict[str, float]:
    if not raw:
        raise ValueError("val_seed_delta_sd_by_scale must be non-empty (R5.5)")
    out: dict[str, float] = {}
    for k, v in raw.items():
        if isinstance(v, bool):
            raise TypeError(f"val_seed_delta_sd for scale {k!r} cannot be bool")
        sd_val = float(v)
        if not math.isfinite(sd_val) or sd_val < 0.0:
            raise ValueError(
                f"val_seed_delta_sd for scale {k!r} must be finite and >= 0, got {v!r}"
            )
        key = _scale_key(k)
        if key in out:
            raise ValueError(f"Duplicate canonical scale key {key!r} in val_seed_delta_sd_by_scale")
        out[key] = sd_val
    return dict(sorted(out.items(), key=lambda item: float(item[0])))


def compute_val_seed_delta_sd_by_scale(
    candidate_val_obj_by_scale_seed: Mapping[float, Mapping[int, float]],
    reference_val_obj_by_scale_seed: Mapping[float, Mapping[int, float]],
) -> dict[str, float]:
    """Compute between-seed SD of Delta J = J_cand - J_ref on RL-val per scale (frozen pre-test)."""
    if not candidate_val_obj_by_scale_seed:
        raise ValueError("candidate_val_obj_by_scale_seed must be non-empty")
    cand_scales = {_scale_key(s): s for s in candidate_val_obj_by_scale_seed}
    ref_scales = {_scale_key(s): s for s in reference_val_obj_by_scale_seed}
    if set(cand_scales) != set(ref_scales):
        raise ValueError(
            f"Scale mismatch between candidate {sorted(cand_scales)} and reference {sorted(ref_scales)}"
        )
    out: dict[str, float] = {}
    for key in sorted(cand_scales, key=float):
        cand_map = candidate_val_obj_by_scale_seed[cand_scales[key]]
        ref_map = reference_val_obj_by_scale_seed[ref_scales[key]]
        if set(cand_map) != set(ref_map) or not cand_map:
            raise ValueError(f"Seed mismatch or empty seeds on RL-val for scale {key!r}")
        deltas = [float(cand_map[s]) - float(ref_map[s]) for s in sorted(cand_map)]
        if any(not math.isfinite(d) for d in deltas):
            raise ValueError(f"Non-finite Delta J on RL-val for scale {key!r}")
        if len(deltas) < 2:
            out[key] = 0.0
        else:
            mean_d = sum(deltas) / len(deltas)
            var_d = sum((d - mean_d) ** 2 for d in deltas) / (len(deltas) - 1)
            out[key] = float(math.sqrt(var_d))
    return out


@dataclass(frozen=True)
class ValSelectionFreeze:
    """Frozen Phase-1 (RL-val) selection artifact written with SHA-256 before opening RL-test."""

    selected_candidate_policy: str
    selected_candidate_method: str
    selected_candidate_feature_schema: str
    selected_candidate_params: Json
    selected_candidate_val_deploy_obj_mean: float
    selected_candidate_val_deploy_obj_sd: float
    selected_reference_policy: str
    selected_reference_val_obj_mean: float
    selected_reference_val_obj_sd: float
    val_seed_delta_sd_by_scale: dict[str, float]
    selection_scenario: str
    selection_scale: float
    objective_lambda: float
    n_seeds: int
    val_split_seed: int
    bin_spec_sha256: str
    d_bar_ref_by_scenario: dict[str, float]
    other_scale_eval_mode: str = "method_ii_fixed_policy_from_main_scale"

    def canonical_payload(self) -> Json:
        return {
            "selected_candidate_policy": self.selected_candidate_policy,
            "selected_candidate_method": self.selected_candidate_method,
            "selected_candidate_feature_schema": self.selected_candidate_feature_schema,
            "selected_candidate_params": self.selected_candidate_params,
            "selected_candidate_val_deploy_obj_mean": float(
                self.selected_candidate_val_deploy_obj_mean
            ),
            "selected_candidate_val_deploy_obj_sd": float(
                self.selected_candidate_val_deploy_obj_sd
            ),
            "selected_reference_policy": self.selected_reference_policy,
            "selected_reference_val_obj_mean": float(self.selected_reference_val_obj_mean),
            "selected_reference_val_obj_sd": float(self.selected_reference_val_obj_sd),
            "val_seed_delta_sd_by_scale": _canonicalize_val_seed_delta_sd_by_scale(
                self.val_seed_delta_sd_by_scale
            ),
            "selection_scenario": self.selection_scenario,
            "selection_scale": float(self.selection_scale),
            "objective_lambda": float(self.objective_lambda),
            "n_seeds": int(self.n_seeds),
            "val_split_seed": int(self.val_split_seed),
            "bin_spec_sha256": self.bin_spec_sha256,
            "d_bar_ref_by_scenario": {
                k: float(v) for k, v in sorted(self.d_bar_ref_by_scenario.items())
            },
            "other_scale_eval_mode": self.other_scale_eval_mode,
        }

    def sha256(self) -> str:
        raw = json.dumps(self.canonical_payload(), sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        return hashlib.sha256(raw).hexdigest()

    def to_dict(self) -> Json:
        return {**self.canonical_payload(), "sha256": self.sha256()}

    def write_frozen_file(self, path: Path) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        return str(payload["sha256"])

    @classmethod
    def load_and_verify_frozen_file(cls, path: Path) -> ValSelectionFreeze:
        if not path.is_file():
            raise ValueError(
                f"Frozen RL-val selection file missing at {path}; refusing to open RL-test (R5.5)"
            )
        data = json.loads(path.read_text(encoding="utf-8"))
        expected_sha = str(data.get("sha256", ""))
        if not expected_sha:
            raise ValueError("Frozen RL-val selection file missing sha256 digest")
        if "val_seed_delta_sd_by_scale" not in data or not isinstance(
            data["val_seed_delta_sd_by_scale"], dict
        ):
            raise ValueError(
                "Frozen RL-val selection file missing val_seed_delta_sd_by_scale (R5.5)"
            )
        freeze = cls(
            selected_candidate_policy=str(data["selected_candidate_policy"]),
            selected_candidate_method=str(data["selected_candidate_method"]),
            selected_candidate_feature_schema=str(data["selected_candidate_feature_schema"]),
            selected_candidate_params=dict(data["selected_candidate_params"]),
            selected_candidate_val_deploy_obj_mean=float(
                data["selected_candidate_val_deploy_obj_mean"]
            ),
            selected_candidate_val_deploy_obj_sd=float(
                data["selected_candidate_val_deploy_obj_sd"]
            ),
            selected_reference_policy=str(data["selected_reference_policy"]),
            selected_reference_val_obj_mean=float(data["selected_reference_val_obj_mean"]),
            selected_reference_val_obj_sd=float(data["selected_reference_val_obj_sd"]),
            val_seed_delta_sd_by_scale=_canonicalize_val_seed_delta_sd_by_scale(
                data["val_seed_delta_sd_by_scale"]
            ),
            selection_scenario=str(data["selection_scenario"]),
            selection_scale=float(data["selection_scale"]),
            objective_lambda=float(data["objective_lambda"]),
            n_seeds=int(data["n_seeds"]),
            val_split_seed=int(data["val_split_seed"]),
            bin_spec_sha256=str(data["bin_spec_sha256"]),
            d_bar_ref_by_scenario={
                str(k): float(v) for k, v in dict(data["d_bar_ref_by_scenario"]).items()
            },
            other_scale_eval_mode=str(
                data.get("other_scale_eval_mode", "method_ii_fixed_policy_from_main_scale")
            ),
        )
        computed = freeze.sha256()
        if computed != expected_sha:
            raise ValueError(
                f"Frozen RL-val selection sha256 mismatch: expected {expected_sha!r}, got {computed!r}"
            )
        return freeze


def select_candidate_and_reference_on_val(
    learned_candidates: Sequence[ValCandidateSummary],
    fixed_val_summary: Mapping[str, tuple[float, float]],
    *,
    val_seed_delta_sd_by_scale: Mapping[float | str, float]
    | Mapping[str, float]
    | Mapping[float, float],
    selection_scenario: str = "pfa-main",
    selection_scale: float = 1.0,
    objective_lambda: float = 0.1,
    n_seeds: int,
    val_split_seed: int,
    bin_spec_sha256: str,
    d_bar_ref_by_scenario: Mapping[str, float],
    tie_tol: float = 1e-12,
) -> ValSelectionFreeze:
    """Select exactly 1 learned candidate (tie-break by simplicity) & 1 fixed reference on RL-val."""
    if not learned_candidates:
        raise ValueError("Need at least one learned candidate summary on RL-val")
    if not fixed_val_summary:
        raise ValueError("Need at least one fixed policy summary on RL-val")
    frozen_sds = _canonicalize_val_seed_delta_sd_by_scale(val_seed_delta_sd_by_scale)

    max_obj = max(c.val_deploy_obj_mean for c in learned_candidates)
    tied = [c for c in learned_candidates if abs(c.val_deploy_obj_mean - max_obj) <= tie_tol]
    best_cand = min(
        tied,
        key=lambda c: (SIMPLICITY_RANK.get(c.method, 99), c.policy_name),
    )

    best_ref_name = max(
        fixed_val_summary,
        key=lambda name: (fixed_val_summary[name][0], -ord(name[0])),
    )
    ref_mean, ref_sd = fixed_val_summary[best_ref_name]

    return ValSelectionFreeze(
        selected_candidate_policy=best_cand.policy_name,
        selected_candidate_method=best_cand.method,
        selected_candidate_feature_schema=best_cand.feature_schema,
        selected_candidate_params=best_cand.params,
        selected_candidate_val_deploy_obj_mean=best_cand.val_deploy_obj_mean,
        selected_candidate_val_deploy_obj_sd=best_cand.val_deploy_obj_sd,
        selected_reference_policy=best_ref_name,
        selected_reference_val_obj_mean=float(ref_mean),
        selected_reference_val_obj_sd=float(ref_sd),
        val_seed_delta_sd_by_scale=frozen_sds,
        selection_scenario=selection_scenario,
        selection_scale=float(selection_scale),
        objective_lambda=float(objective_lambda),
        n_seeds=int(n_seeds),
        val_split_seed=int(val_split_seed),
        bin_spec_sha256=bin_spec_sha256,
        d_bar_ref_by_scenario={k: float(v) for k, v in d_bar_ref_by_scenario.items()},
    )


@dataclass(frozen=True)
class DeploymentGateParams:
    """Pre-registered 4-condition deployment rule evaluated once on RL-test (R5.5)."""

    min_ci95_low_main_scale: float = 0.0
    max_other_scale_loss_sd_mult: float = 1.0
    require_zero_pedagogical_violations: bool = True
    min_positive_seed_fraction: float = 0.8
    require_loso_positive: bool = True


def evaluate_deployment_gate(
    freeze: ValSelectionFreeze,
    test_three_source_report: Json,
    *,
    pedagogical_violations: int,
    params: DeploymentGateParams | None = None,
) -> Json:
    """Evaluate all 4 pre-registered R5.5 deployment criteria on RL-test (val-frozen thresholds only)."""
    rule = params or DeploymentGateParams()
    s1 = test_three_source_report["source_1_persona_bootstrap_at_main_scale"]
    s2_sum = test_three_source_report["source_2_training_seeds_at_main_scale"]["summary"]
    s3_scales = test_three_source_report["source_3_simulator_effect_scales"]["by_scale"]

    # (1) CI 95% lower bound of Delta J > 0 at pfa-main scale 1
    ci_low = float(s1["ci95_low_objective"])
    cond1 = ci_low > rule.min_ci95_low_main_scale

    # (2) Does not lose to reference by more than 1 between-seed SD at other scales.
    #     Strictly uses frozen RL-val between-seed SD of Delta J per scale; NEVER reads test SD.
    frozen_sds = _canonicalize_val_seed_delta_sd_by_scale(freeze.val_seed_delta_sd_by_scale)
    main_key = _scale_key(freeze.selection_scale)
    expected_other_keys = {k for k in frozen_sds if k != main_key}
    observed_other_keys: set[str] = set()
    checked_scales: list[Json] = []
    other_scale_failures: list[Json] = []
    for row in s3_scales:
        sc = float(row["scale"])
        key = _scale_key(sc)
        if key == main_key:
            continue
        if key not in frozen_sds:
            raise ValueError(
                f"Test scale {sc!r} missing from frozen val_seed_delta_sd_by_scale (R5.5)"
            )
        observed_other_keys.add(key)
        mean_d = float(row["seed_summary"]["mean_delta_objective"])
        val_sd = float(frozen_sds[key])
        allowed_loss = rule.max_other_scale_loss_sd_mult * val_sd
        audit_row: Json = {
            "scale": sc,
            "mean_delta_objective": mean_d,
            "frozen_val_seed_delta_sd": val_sd,
            "allowed_loss_limit": -allowed_loss,
            "passed": mean_d >= -allowed_loss,
        }
        checked_scales.append(audit_row)
        if mean_d < -allowed_loss:
            other_scale_failures.append(audit_row)
    missing_from_test = sorted(expected_other_keys - observed_other_keys, key=float)
    if missing_from_test:
        raise ValueError(
            f"Frozen non-primary scales missing from RL-test report: {missing_from_test}"
        )
    cond2 = len(other_scale_failures) == 0

    # (3) Obeys pedagogical constraints (0 violations)
    cond3 = (pedagogical_violations == 0) if rule.require_zero_pedagogical_violations else True

    # (4) Not driven by a single outlier seed:
    #     Delta > 0 in >= ceil(0.8 * n_seeds) seeds AND LOSO min mean Delta > 0
    n_seeds = int(s2_sum["n_seeds"])
    n_pos = int(s2_sum["n_positive_seeds"])
    required_pos = math.ceil(rule.min_positive_seed_fraction * n_seeds)
    loso_min = float(s2_sum["loso_min_mean_delta_objective"])
    cond4_pos = n_pos >= required_pos
    cond4_loso = (loso_min > 0.0) if rule.require_loso_positive else True
    cond4 = cond4_pos and cond4_loso

    passed = cond1 and cond2 and cond3 and cond4
    reasons: list[str] = []
    if not cond1:
        reasons.append(
            f"Condition (1) failed: CI95 low {ci_low:+.5f} <= {rule.min_ci95_low_main_scale}"
        )
    if not cond2:
        reasons.append(f"Condition (2) failed at other scales: {other_scale_failures}")
    if not cond3:
        reasons.append(f"Condition (3) failed: pedagogical_violations={pedagogical_violations}")
    if not cond4:
        reasons.append(
            f"Condition (4) failed: n_positive_seeds={n_pos}/{n_seeds} (need >= {required_pos}), "
            f"loso_min={loso_min:+.5f}"
        )

    return {
        "passed": passed,
        "decision": "deploy_candidate" if passed else "deploy_reference",
        "deployed_policy": (
            freeze.selected_candidate_policy if passed else freeze.selected_reference_policy
        ),
        "conditions": {
            "cond1_ci95_low_gt_zero_main_scale": {"passed": cond1, "ci95_low": ci_low},
            "cond2_no_loss_gt_1sd_other_scales": {
                "passed": cond2,
                "threshold_source": "frozen_val_seed_delta_sd_by_scale",
                "checked_scales": checked_scales,
                "failures": other_scale_failures,
            },
            "cond3_pedagogical_compliance": {
                "passed": cond3,
                "pedagogical_violations": int(pedagogical_violations),
            },
            "cond4_seed_robustness": {
                "passed": cond4,
                "n_positive_seeds": n_pos,
                "required_positive_seeds": required_pos,
                "n_seeds": n_seeds,
                "loso_min_mean_delta": loso_min,
            },
        },
        "failure_reasons": reasons,
    }
