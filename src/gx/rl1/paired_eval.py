"""Paired CRN evaluator, persona split A1, cluster bootstrap (5000x), and 3-source uncertainty (R5.4, R5.15)."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from gx.config import RL1, PolicySpec
from gx.ports import Json
from gx.rl1.crn import RandomStreamRegistry, RandomStreamStrategy
from gx.rl1.env import DynamicsRegistry, LearnerEnv, SimulatorDynamicsStrategy
from gx.rl1.initial_state import InitialStateRegistry, InitialStateStrategy
from gx.rl1.model import LearnerModel
from gx.rl1.online_ability import split_rl_val_users
from gx.rl1.policies import PolicyRegistry
from gx.rl1.types import Profile

PERSONA_CI_DISCLOSURE = (
    "CI bootstrap 95% phản ánh bất định lấy mẫu giữa persona trong simulator; "
    "KHÔNG diễn giải CI hẹp theo persona là độ ổn định qua seed huấn luyện hay hiệu quả trên sinh viên thật (R5.15)."
)


@dataclass(frozen=True)
class RlPersonaSplit:
    """Disjoint A1 persona split: RL-train & RL-val (halves of val) + RL-test (test)."""

    rl_train: list[Profile]
    rl_val: list[Profile]
    rl_test: list[Profile]
    val_split_seed: int

    def summary(self) -> Json:
        return {
            "val_split_seed": self.val_split_seed,
            "n_rl_train": len(self.rl_train),
            "n_rl_val": len(self.rl_val),
            "n_rl_test": len(self.rl_test),
        }


def split_val_and_test_personas(
    val_profiles: Sequence[Profile],
    test_profiles: Sequence[Profile],
    *,
    val_split_seed: int,
    train_users: Collection[str] = (),
    min_personas_per_split: int = 1,
) -> RlPersonaSplit:
    """Split val personas into disjoint RL-train/RL-val (SHA-256) and guard zero overlap (A1)."""
    val_by_id = {str(p["user_id"]): p for p in val_profiles}
    test_by_id = {str(p["user_id"]): p for p in test_profiles}
    if len(val_by_id) != len(val_profiles):
        raise ValueError("Duplicate user_id detected in val_profiles")
    if len(test_by_id) != len(test_profiles):
        raise ValueError("Duplicate user_id detected in test_profiles")

    train_set = {str(u) for u in train_users}
    val_set = set(val_by_id)
    test_set = set(test_by_id)
    if val_set & test_set:
        raise ValueError("Persona split leakage: val_profiles and test_profiles overlap")
    if val_set & train_set:
        raise ValueError("Persona split leakage: val_profiles and PFA train_users overlap")
    if test_set & train_set:
        raise ValueError("Persona split leakage: test_profiles and PFA train_users overlap")

    rl_train_ids, rl_val_ids = split_rl_val_users(sorted(val_set), seed=val_split_seed)
    rl_train = [val_by_id[uid] for uid in rl_train_ids]
    rl_val = [val_by_id[uid] for uid in rl_val_ids]
    rl_test = [test_by_id[uid] for uid in sorted(test_set)]

    for split_name, grp in (("rl_train", rl_train), ("rl_val", rl_val), ("rl_test", rl_test)):
        if len(grp) < min_personas_per_split:
            raise ValueError(
                f"Split {split_name!r} has {len(grp)} personas < required minimum {min_personas_per_split}"
            )
    return RlPersonaSplit(
        rl_train=rl_train,
        rl_val=rl_val,
        rl_test=rl_test,
        val_split_seed=val_split_seed,
    )


@dataclass(frozen=True)
class PersonaEpisodeOutcome:
    """Per-persona sufficient statistics allowing exact ratio-of-totals recomputation."""

    user_id: str
    solved_sum: int
    n_problems: int
    hint_sum: int
    n_decisions: int
    dropout_sum: int

    def objective(self, objective_lambda: float) -> float:
        if self.n_problems < 1 or self.n_decisions < 1:
            raise ValueError(f"Invalid empty episode outcome for persona {self.user_id!r}")
        ac_rate = float(self.solved_sum) / float(self.n_problems)
        mean_hint = float(self.hint_sum) / float(self.n_decisions)
        return float(ac_rate - float(objective_lambda) * mean_hint)


@dataclass(frozen=True)
class PooledPolicyMetrics:
    """Exact pooled evaluation metrics matching evaluation.py's ratio-of-totals formula."""

    ac_rate: float
    dropout_rate: float
    mean_hint: float
    objective: float
    n_personas: int
    total_problems: int
    total_decisions: int


def pooled_metrics(
    outcomes: Sequence[PersonaEpisodeOutcome], objective_lambda: float
) -> PooledPolicyMetrics:
    """Compute exact pooled AC rate, dropout rate, mean hint, and objective from persona outcomes."""
    if not outcomes:
        raise ValueError("Cannot compute pooled_metrics on empty outcomes")
    tot_solved = sum(o.solved_sum for o in outcomes)
    tot_problems = sum(o.n_problems for o in outcomes)
    tot_hints = sum(o.hint_sum for o in outcomes)
    tot_decisions = sum(o.n_decisions for o in outcomes)
    tot_drops = sum(o.dropout_sum for o in outcomes)
    if tot_problems < 1 or tot_decisions < 1:
        raise ValueError("Pooled outcomes must have positive problem and decision counts")
    ac_rate = float(tot_solved) / float(tot_problems)
    mean_hint = float(tot_hints) / float(tot_decisions)
    dropout_rate = float(tot_drops) / float(tot_problems)
    return PooledPolicyMetrics(
        ac_rate=ac_rate,
        dropout_rate=dropout_rate,
        mean_hint=mean_hint,
        objective=float(ac_rate - float(objective_lambda) * mean_hint),
        n_personas=len(outcomes),
        total_problems=tot_problems,
        total_decisions=tot_decisions,
    )


def evaluate_policy_outcomes(
    model: LearnerModel,
    profiles: Sequence[Profile],
    difficulties: Sequence[float],
    settings: RL1,
    registry: PolicyRegistry,
    spec: PolicySpec,
    seed: int,
    scale: float,
    *,
    scenario_label: str = "default",
    rng_mode: str | RandomStreamStrategy = "crn",
    random_stream_registry: RandomStreamRegistry | None = None,
    dynamics: SimulatorDynamicsStrategy | None = None,
    dynamics_registry: DynamicsRegistry | None = None,
    initial_state: InitialStateStrategy | str = "history_terminal",
    initial_state_registry: InitialStateRegistry | None = None,
) -> tuple[list[PersonaEpisodeOutcome], PooledPolicyMetrics]:
    """Evaluate a single policy on profiles, returning per-persona outcomes and exact pooled metrics."""
    if not profiles:
        raise ValueError("evaluate_policy_outcomes requires at least one persona")
    outcomes: list[PersonaEpisodeOutcome] = []
    for index, profile in enumerate(profiles):
        env = LearnerEnv(
            model,
            profile,
            difficulties,
            settings,
            scale,
            dynamics=dynamics,
            dynamics_registry=dynamics_registry,
            initial_state=initial_state,
            initial_state_registry=initial_state_registry,
            rng_mode=rng_mode,
            scenario_label=scenario_label,
            random_stream_registry=random_stream_registry,
        )
        env_seed = (
            int(seed)
            if (rng_mode == "crn" or (not isinstance(rng_mode, str) and rng_mode.name == "crn"))
            else int(seed) * 100003 + index
        )
        observation, _ = env.reset(seed=env_seed)
        policy = registry.create(spec, int(seed) * 100019 + index)
        solved_sum = 0
        n_problems = 0
        hint_sum = 0
        n_decisions = 0
        dropout_sum = 0
        done = False
        while not done:
            observation, _, done, _, info = env.step(policy.action(observation))
            hint_sum += int(info["hint_level"])
            n_decisions += 1
            if info["problem_finished"]:
                ac_flag = int(info["ac"])
                solved_sum += ac_flag
                dropout_sum += int(info["dropout"])
                n_problems += 1
        outcomes.append(
            PersonaEpisodeOutcome(
                user_id=str(profile["user_id"]),
                solved_sum=solved_sum,
                n_problems=n_problems,
                hint_sum=hint_sum,
                n_decisions=n_decisions,
                dropout_sum=dropout_sum,
            )
        )
    return outcomes, pooled_metrics(outcomes, settings.objective_lambda)


@dataclass(frozen=True)
class PairedBootstrapResult:
    """Paired cluster bootstrap (by persona) recomputing exact pooled numerator/denominator ratios."""

    candidate_policy: str
    reference_policy: str
    objective_lambda: float
    n_personas: int
    n_bootstrap: int
    bootstrap_seed: int
    point_delta_objective: float
    bootstrap_mean_delta_objective: float
    ci95_low_objective: float
    ci95_high_objective: float
    bootstrap_se_objective: float
    point_delta_ac: float
    ci95_low_ac: float
    ci95_high_ac: float
    point_delta_mean_hint: float
    ci95_low_mean_hint: float
    ci95_high_mean_hint: float
    persona_delta_mean: float
    persona_delta_sd: float

    def to_dict(self) -> Json:
        return {
            "candidate_policy": self.candidate_policy,
            "reference_policy": self.reference_policy,
            "objective_lambda": self.objective_lambda,
            "n_personas": self.n_personas,
            "n_bootstrap": self.n_bootstrap,
            "bootstrap_seed": self.bootstrap_seed,
            "point_delta_objective": self.point_delta_objective,
            "bootstrap_mean_delta_objective": self.bootstrap_mean_delta_objective,
            "ci95_low_objective": self.ci95_low_objective,
            "ci95_high_objective": self.ci95_high_objective,
            "bootstrap_se_objective": self.bootstrap_se_objective,
            "point_delta_ac": self.point_delta_ac,
            "ci95_low_ac": self.ci95_low_ac,
            "ci95_high_ac": self.ci95_high_ac,
            "point_delta_mean_hint": self.point_delta_mean_hint,
            "ci95_low_mean_hint": self.ci95_low_mean_hint,
            "ci95_high_mean_hint": self.ci95_high_mean_hint,
            "persona_delta_mean": self.persona_delta_mean,
            "persona_delta_sd": self.persona_delta_sd,
            "disclosure": PERSONA_CI_DISCLOSURE,
        }


def _outcomes_arrays(
    outcomes: Sequence[PersonaEpisodeOutcome],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    solved = np.asarray([o.solved_sum for o in outcomes], dtype=np.float64)
    probs = np.asarray([o.n_problems for o in outcomes], dtype=np.float64)
    hints = np.asarray([o.hint_sum for o in outcomes], dtype=np.float64)
    decs = np.asarray([o.n_decisions for o in outcomes], dtype=np.float64)
    return solved, probs, hints, decs


def paired_cluster_bootstrap(
    candidate_outcomes: Sequence[PersonaEpisodeOutcome],
    reference_outcomes: Sequence[PersonaEpisodeOutcome],
    *,
    candidate_name: str,
    reference_name: str,
    objective_lambda: float = 0.1,
    n_bootstrap: int = 5000,
    bootstrap_seed: int = 20261125,
    chunk_size: int = 500,
) -> PairedBootstrapResult:
    """Run paired cluster bootstrap over personas, recomputing pooled AC and mean_hint ratios."""
    if not candidate_outcomes or len(candidate_outcomes) != len(reference_outcomes):
        raise ValueError("Paired bootstrap requires non-empty outcome sequences of equal length")
    if [o.user_id for o in candidate_outcomes] != [o.user_id for o in reference_outcomes]:
        raise ValueError("Paired bootstrap requires identical persona user_id ordering")
    if n_bootstrap < 2:
        raise ValueError(f"n_bootstrap must be >= 2, got {n_bootstrap!r}")
    if isinstance(bootstrap_seed, bool) or bootstrap_seed < 0:
        raise ValueError(f"bootstrap_seed must be a nonnegative integer, got {bootstrap_seed!r}")

    lam = float(objective_lambda)
    n_personas = len(candidate_outcomes)
    cand_m = pooled_metrics(candidate_outcomes, lam)
    ref_m = pooled_metrics(reference_outcomes, lam)
    point_d_obj = float(cand_m.objective - ref_m.objective)
    point_d_ac = float(cand_m.ac_rate - ref_m.ac_rate)
    point_d_hint = float(cand_m.mean_hint - ref_m.mean_hint)

    persona_deltas = np.asarray(
        [
            c.objective(lam) - r.objective(lam)
            for c, r in zip(candidate_outcomes, reference_outcomes, strict=True)
        ],
        dtype=np.float64,
    )
    persona_d_mean = float(np.mean(persona_deltas))
    persona_d_sd = float(np.std(persona_deltas, ddof=1)) if n_personas > 1 else 0.0

    cs, cp, ch, cd = _outcomes_arrays(candidate_outcomes)
    rs, rp, rh, rd = _outcomes_arrays(reference_outcomes)

    rng = np.random.default_rng(np.random.SeedSequence(int(bootstrap_seed)))
    boot_d_obj = np.empty(n_bootstrap, dtype=np.float64)
    boot_d_ac = np.empty(n_bootstrap, dtype=np.float64)
    boot_d_hint = np.empty(n_bootstrap, dtype=np.float64)

    offset = 0
    while offset < n_bootstrap:
        cur = min(chunk_size, n_bootstrap - offset)
        idx = rng.integers(0, n_personas, size=(cur, n_personas))
        cand_ac_b = np.sum(cs[idx], axis=1) / np.sum(cp[idx], axis=1)
        cand_hint_b = np.sum(ch[idx], axis=1) / np.sum(cd[idx], axis=1)
        ref_ac_b = np.sum(rs[idx], axis=1) / np.sum(rp[idx], axis=1)
        ref_hint_b = np.sum(rh[idx], axis=1) / np.sum(rd[idx], axis=1)
        d_ac_b = cand_ac_b - ref_ac_b
        d_hint_b = cand_hint_b - ref_hint_b
        boot_d_ac[offset : offset + cur] = d_ac_b
        boot_d_hint[offset : offset + cur] = d_hint_b
        boot_d_obj[offset : offset + cur] = d_ac_b - lam * d_hint_b
        offset += cur

    ci_lo_obj, ci_hi_obj = (float(v) for v in np.percentile(boot_d_obj, [2.5, 97.5]))
    ci_lo_ac, ci_hi_ac = (float(v) for v in np.percentile(boot_d_ac, [2.5, 97.5]))
    ci_lo_hint, ci_hi_hint = (float(v) for v in np.percentile(boot_d_hint, [2.5, 97.5]))

    return PairedBootstrapResult(
        candidate_policy=candidate_name,
        reference_policy=reference_name,
        objective_lambda=lam,
        n_personas=n_personas,
        n_bootstrap=n_bootstrap,
        bootstrap_seed=int(bootstrap_seed),
        point_delta_objective=point_d_obj,
        bootstrap_mean_delta_objective=float(np.mean(boot_d_obj)),
        ci95_low_objective=ci_lo_obj,
        ci95_high_objective=ci_hi_obj,
        bootstrap_se_objective=float(np.std(boot_d_obj, ddof=1)),
        point_delta_ac=point_d_ac,
        ci95_low_ac=ci_lo_ac,
        ci95_high_ac=ci_hi_ac,
        point_delta_mean_hint=point_d_hint,
        ci95_low_mean_hint=ci_lo_hint,
        ci95_high_mean_hint=ci_hi_hint,
        persona_delta_mean=persona_d_mean,
        persona_delta_sd=persona_d_sd,
    )


def _aggregate_outcomes_across_seeds(
    outcomes_by_seed: Mapping[int, Sequence[PersonaEpisodeOutcome]],
) -> list[PersonaEpisodeOutcome]:
    """Sum per-persona numerators/denominators across replicate seeds for pooled persona bootstrap."""
    seeds = sorted(outcomes_by_seed)
    if not seeds:
        raise ValueError("outcomes_by_seed must be non-empty")
    ref_ids = [o.user_id for o in outcomes_by_seed[seeds[0]]]
    for s in seeds[1:]:
        if [o.user_id for o in outcomes_by_seed[s]] != ref_ids:
            raise ValueError(f"Persona ordering mismatch across replicate seeds (seed {s})")
    aggregated: list[PersonaEpisodeOutcome] = []
    for idx, uid in enumerate(ref_ids):
        aggregated.append(
            PersonaEpisodeOutcome(
                user_id=uid,
                solved_sum=sum(outcomes_by_seed[s][idx].solved_sum for s in seeds),
                n_problems=sum(outcomes_by_seed[s][idx].n_problems for s in seeds),
                hint_sum=sum(outcomes_by_seed[s][idx].hint_sum for s in seeds),
                n_decisions=sum(outcomes_by_seed[s][idx].n_decisions for s in seeds),
                dropout_sum=sum(outcomes_by_seed[s][idx].dropout_sum for s in seeds),
            )
        )
    return aggregated


def build_three_source_uncertainty_report(
    *,
    scenario_label: str,
    candidate_name: str,
    reference_name: str,
    main_scale: float,
    objective_lambda: float,
    candidate_outcomes_by_scale_seed: Mapping[float, Mapping[int, Sequence[PersonaEpisodeOutcome]]],
    reference_outcomes_by_scale_seed: Mapping[float, Mapping[int, Sequence[PersonaEpisodeOutcome]]],
    n_bootstrap: int = 5000,
    bootstrap_seed: int = 20261125,
) -> Json:
    """Build R5.15 report separating (1) persona CI, (2) training-seed variation, (3) scale sensitivity."""
    scales = sorted(float(sc) for sc in candidate_outcomes_by_scale_seed)
    if float(main_scale) not in scales:
        raise ValueError(f"main_scale {main_scale!r} missing from outcomes scales {scales!r}")

    scale_rows: list[Json] = []
    main_seed_rows: list[Json] = []
    main_persona_bootstrap: Json = {}
    main_seed_summary: Json = {}

    for idx_sc, sc in enumerate(scales):
        cand_by_seed = candidate_outcomes_by_scale_seed[sc]
        ref_by_seed = reference_outcomes_by_scale_seed[sc]
        seeds = sorted(cand_by_seed)
        if sorted(ref_by_seed) != seeds:
            raise ValueError(
                f"Replicate seed sets differ between candidate and reference at scale {sc}"
            )

        per_seed_rows: list[Json] = []
        d_objs: list[float] = []
        d_acs: list[float] = []
        d_hints: list[float] = []
        for s in seeds:
            cm = pooled_metrics(cand_by_seed[s], objective_lambda)
            rm = pooled_metrics(ref_by_seed[s], objective_lambda)
            d_obj = float(cm.objective - rm.objective)
            d_ac = float(cm.ac_rate - rm.ac_rate)
            d_hint = float(cm.mean_hint - rm.mean_hint)
            d_objs.append(d_obj)
            d_acs.append(d_ac)
            d_hints.append(d_hint)
            per_seed_rows.append(
                {
                    "seed": int(s),
                    "candidate_objective": cm.objective,
                    "reference_objective": rm.objective,
                    "delta_objective": d_obj,
                    "delta_ac": d_ac,
                    "delta_mean_hint": d_hint,
                }
            )

        pooled_cand = _aggregate_outcomes_across_seeds(cand_by_seed)
        pooled_ref = _aggregate_outcomes_across_seeds(ref_by_seed)
        boot = paired_cluster_bootstrap(
            pooled_cand,
            pooled_ref,
            candidate_name=candidate_name,
            reference_name=reference_name,
            objective_lambda=objective_lambda,
            n_bootstrap=n_bootstrap,
            bootstrap_seed=bootstrap_seed + idx_sc * 1009,
        )

        seed_mean = float(np.mean(d_objs))
        seed_sd = float(np.std(d_objs, ddof=1)) if len(d_objs) > 1 else None
        loso_means = (
            [
                float(np.mean([v for j, v in enumerate(d_objs) if j != i]))
                for i in range(len(d_objs))
            ]
            if len(d_objs) > 1
            else [seed_mean]
        )
        seed_summary: Json = {
            "n_seeds": len(d_objs),
            "mean_delta_objective": seed_mean,
            "sd_delta_objective": seed_sd,
            "mean_delta_ac": float(np.mean(d_acs)),
            "mean_delta_mean_hint": float(np.mean(d_hints)),
            "n_positive_seeds": int(sum(v > 0.0 for v in d_objs)),
            "loso_min_mean_delta_objective": float(min(loso_means)),
        }
        scale_rows.append(
            {
                "scale": sc,
                "seed_summary": seed_summary,
                "persona_bootstrap": boot.to_dict(),
            }
        )
        if sc == float(main_scale):
            main_seed_rows = per_seed_rows
            main_persona_bootstrap = boot.to_dict()
            main_seed_summary = seed_summary

    signs = {
        1
        if r["seed_summary"]["mean_delta_objective"] > 0
        else (-1 if r["seed_summary"]["mean_delta_objective"] < 0 else 0)
        for r in scale_rows
    }
    return {
        "scenario": scenario_label,
        "candidate_policy": candidate_name,
        "reference_policy": reference_name,
        "main_scale": float(main_scale),
        "objective_lambda": float(objective_lambda),
        "source_1_persona_bootstrap_at_main_scale": main_persona_bootstrap,
        "source_2_training_seeds_at_main_scale": {
            "per_seed": main_seed_rows,
            "summary": main_seed_summary,
        },
        "source_3_simulator_effect_scales": {
            "by_scale": scale_rows,
            "delta_sign_changes_across_scales": len(signs - {0}) > 1,
        },
        "disclosure": PERSONA_CI_DISCLOSURE,
    }


def format_three_source_uncertainty_markdown(report: Json) -> str:
    """Render R5.15 report as 3 strictly separated Markdown tables."""
    s1 = report["source_1_persona_bootstrap_at_main_scale"]
    s2 = report["source_2_training_seeds_at_main_scale"]
    s3 = report["source_3_simulator_effect_scales"]
    lines = [
        f"### Báo cáo 3 nguồn bất định (`{report['scenario']}`: `{report['candidate_policy']}` vs `{report['reference_policy']}`)",
        "",
        f"> {report['disclosure']}",
        "",
        f"#### 1. Bất định giữa persona — Paired Cluster Bootstrap ({s1['n_bootstrap']} lần, `scale={report['main_scale']}`, `λ={report['objective_lambda']}`)",
        "",
        "| N personas | Point ΔJ | CI 95% ΔJ | Bootstrap SE | Point ΔAC | CI 95% ΔAC | Point Δhint | CI 95% Δhint |",
        "|---:|---:|---|---:|---:|---|---:|---|",
        (
            f"| {s1['n_personas']} | {s1['point_delta_objective']:+.5f} | "
            f"[{s1['ci95_low_objective']:+.5f}, {s1['ci95_high_objective']:+.5f}] | "
            f"{s1['bootstrap_se_objective']:.5f} | {s1['point_delta_ac']:+.5f} | "
            f"[{s1['ci95_low_ac']:+.5f}, {s1['ci95_high_ac']:+.5f}] | "
            f"{s1['point_delta_mean_hint']:+.5f} | "
            f"[{s1['ci95_low_mean_hint']:+.5f}, {s1['ci95_high_mean_hint']:+.5f}] |"
        ),
        "",
        f"#### 2. Bất định giữa seed huấn luyện (`scale={report['main_scale']}`, `λ={report['objective_lambda']}`)",
        "",
        "| Seed | J (ứng viên) | J (đối chứng) | ΔJ | ΔAC | Δhint |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in s2["per_seed"]:
        lines.append(
            f"| {row['seed']} | {row['candidate_objective']:.5f} | {row['reference_objective']:.5f} | "
            f"{row['delta_objective']:+.5f} | {row['delta_ac']:+.5f} | {row['delta_mean_hint']:+.5f} |"
        )
    sm = s2["summary"]
    sd_str = f"{sm['sd_delta_objective']:.5f}" if sm["sd_delta_objective"] is not None else "N/A"
    lines.extend(
        [
            "",
            (
                f"- Tổng hợp seed: mean ΔJ = `{sm['mean_delta_objective']:+.5f} ± {sd_str}` "
                f"(`n_positive = {sm['n_positive_seeds']}/{sm['n_seeds']}`, "
                f"LOSO min mean ΔJ = `{sm['loso_min_mean_delta_objective']:+.5f}`)."
            ),
            "",
            "#### 3. Bất định giả định simulator (theo `effect_scale`)",
            "",
            "| Scale | Mean ΔJ ± SD (giữa seed) | CI 95% ΔJ (persona bootstrap) | Mean ΔAC | Mean Δhint |",
            "|---:|---:|---|---:|---:|",
        ]
    )
    for sc_row in s3["by_scale"]:
        ss = sc_row["seed_summary"]
        pb = sc_row["persona_bootstrap"]
        sc_sd = f"{ss['sd_delta_objective']:.5f}" if ss["sd_delta_objective"] is not None else "N/A"
        lines.append(
            f"| {sc_row['scale']} | {ss['mean_delta_objective']:+.5f} ± {sc_sd} | "
            f"[{pb['ci95_low_objective']:+.5f}, {pb['ci95_high_objective']:+.5f}] | "
            f"{ss['mean_delta_ac']:+.5f} | {ss['mean_delta_mean_hint']:+.5f} |"
        )
    lines.append(f"\n- Đổi dấu ΔJ qua các scale: `{s3['delta_sign_changes_across_scales']}`.")
    return "\n".join(lines)
