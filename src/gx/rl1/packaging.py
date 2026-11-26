"""RL-1 Stage 5 deployment artifact packaging, SHA-256 verification, and private HF upload (R5.6)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from gx.ports import Hub, Json, Publication
from gx.rl1.feature_builder import OnlineBinSpec
from gx.rl1.gd5_gates import ValSelectionFreeze
from gx.rl1.gd5_learners import ThresholdPolicyParams
from gx.rl1.model import LearnerModel
from gx.rl1.pedagogical import PedagogicalGuardParams

DEPLOYMENT_SCHEMA_VERSION = "rl1-gd5-deploy-v1"
THRESHOLD_EXPERIMENT_GATE_LABEL = "chưa đạt cổng R5.5"
REFERENCE_GATE_LABEL = "đối chứng mặc định theo cổng R5.5"
OFFLINE_WEIGHTS_EXPLANATION = (
    "30 file trọng số scale 1,0 trong thư mục offline_analysis_weights/ thuộc các học viên "
    "LinUCB và Q-ext (10 seed × 3 phương pháp) chỉ phục vụ phân tích offline; tách biệt hoàn "
    "toàn với artifact triển khai (NONE+guard mặc định và nhánh thí nghiệm threshold)."
)


def canonical_json_sha256(payload: Json) -> str:
    """Compute deterministic SHA-256 digest of a JSON-serializable dict."""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    return hashlib.sha256(raw).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class DeploymentArtifactBundle:
    """Versioned, SHA-256-verified deployment bundle for PolicyService (R5.6)."""

    schema_version: str
    policy_version: str
    source_run_id: str
    source_git_sha: str
    default_policy: str
    experiment_policy: str
    experiment_gate_label: str
    r55_gate_passed: bool
    r55_deployed_policy: str
    threshold_params: ThresholdPolicyParams
    pedagogical_guard: PedagogicalGuardParams
    scenario_model: LearnerModel
    bin_spec: OnlineBinSpec
    val_selection_freeze_sha256: str
    offline_weights_note: str

    def canonical_payload(self) -> Json:
        return {
            "schema_version": self.schema_version,
            "policy_version": self.policy_version,
            "source_run_id": self.source_run_id,
            "source_git_sha": self.source_git_sha,
            "default_policy": self.default_policy,
            "experiment_policy": self.experiment_policy,
            "experiment_gate_label": self.experiment_gate_label,
            "r55_gate_passed": bool(self.r55_gate_passed),
            "r55_deployed_policy": self.r55_deployed_policy,
            "threshold_params": asdict(self.threshold_params),
            "pedagogical_guard": asdict(self.pedagogical_guard),
            "scenario_model": self.scenario_model.to_dict(),
            "bin_spec": self.bin_spec.to_dict(),
            "val_selection_freeze_sha256": self.val_selection_freeze_sha256,
            "offline_weights_note": self.offline_weights_note,
        }

    def artifact_sha256(self) -> str:
        return canonical_json_sha256(self.canonical_payload())

    def to_dict(self) -> Json:
        return {**self.canonical_payload(), "artifact_sha256": self.artifact_sha256()}

    @classmethod
    def from_dict(cls, data: Json) -> DeploymentArtifactBundle:
        expected_sha = str(data.get("artifact_sha256", ""))
        if not expected_sha:
            raise ValueError("Deployment artifact missing 'artifact_sha256'")
        if str(data.get("schema_version", "")) != DEPLOYMENT_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported deployment artifact schema_version: {data.get('schema_version')!r}"
            )
        tp = data["threshold_params"]
        gd = data["pedagogical_guard"]
        bs = data["bin_spec"]
        bundle = cls(
            schema_version=str(data["schema_version"]),
            policy_version=str(data["policy_version"]),
            source_run_id=str(data["source_run_id"]),
            source_git_sha=str(data["source_git_sha"]),
            default_policy=str(data["default_policy"]),
            experiment_policy=str(data["experiment_policy"]),
            experiment_gate_label=str(data["experiment_gate_label"]),
            r55_gate_passed=bool(data["r55_gate_passed"]),
            r55_deployed_policy=str(data["r55_deployed_policy"]),
            threshold_params=ThresholdPolicyParams(
                p_ac_threshold=float(tp["p_ac_threshold"]),
                min_failures_to_hint=int(tp["min_failures_to_hint"]),
                max_hint_level=int(tp["max_hint_level"]),
            ),
            pedagogical_guard=PedagogicalGuardParams(
                enabled=bool(gd["enabled"]),
                cap_by_meaningful_failures=bool(gd["cap_by_meaningful_failures"]),
                high_ac_threshold=float(gd["high_ac_threshold"]),
                high_ac_max_hint=int(gd["high_ac_max_hint"]),
                heuristic_k=int(gd["heuristic_k"]),
            ),
            scenario_model=LearnerModel(**data["scenario_model"]),
            bin_spec=OnlineBinSpec(
                ability_edges=tuple(float(v) for v in bs["ability_edges"]),
                difficulty_edges=tuple(float(v) for v in bs["difficulty_edges"]),
                n_failure_bins=int(bs["n_failure_bins"]),
                n_progress_bins=int(bs["n_progress_bins"]),
                source_split=str(bs.get("source_split", "rl_train")),
            ),
            val_selection_freeze_sha256=str(data["val_selection_freeze_sha256"]),
            offline_weights_note=str(data["offline_weights_note"]),
        )
        computed = bundle.artifact_sha256()
        if computed != expected_sha:
            raise ValueError(
                f"Deployment artifact sha256 mismatch: expected {expected_sha!r}, got {computed!r}"
            )
        return bundle


def build_deployment_artifact_dir(
    *,
    gd5_artifact_dir: Path,
    output_dir: Path,
    source_run_id: str,
    source_git_sha: str,
    policy_version: str = "rl1-gd5-v1",
) -> tuple[DeploymentArtifactBundle, Path]:
    """Package verified deployment artifact (NONE+guard default + experimental threshold) from a GĐ5 run."""
    freeze_src = gd5_artifact_dir / "val_selection_freeze.json"
    freeze = ValSelectionFreeze.load_and_verify_frozen_file(freeze_src)
    manifest_src = gd5_artifact_dir / "policy_artifacts" / "manifest.json"
    if not manifest_src.is_file():
        raise ValueError(f"Missing source policy_artifacts/manifest.json at {manifest_src}")
    src_manifest: Json = json.loads(manifest_src.read_text(encoding="utf-8"))

    gate_info = src_manifest["deployment_gate_r55"]
    thr_raw = src_manifest["selected_threshold_params"]
    guard_raw = src_manifest["pedagogical_guard"]
    bs_raw = src_manifest["bin_spec"]

    raw_model = src_manifest["scenario_model"]
    deploy_model = LearnerModel(
        coefficients=[float(v) for v in raw_model["coefficients"]],
        ability_sd=float(raw_model["ability_sd"]),
        poisson_coefficients=[float(v) for v in raw_model["poisson_coefficients"]],
        difficulty_mean=float(raw_model["difficulty_mean"]),
        difficulty_sd=float(raw_model["difficulty_sd"]),
        train_users=[],
        train_rows=int(raw_model.get("train_rows", 0)),
        fit_diagnostics={},
        learner_name=str(raw_model.get("learner_name", "pfa")),
        feature_names=[str(v) for v in raw_model["feature_names"]],
    )

    bundle = DeploymentArtifactBundle(
        schema_version=DEPLOYMENT_SCHEMA_VERSION,
        policy_version=policy_version,
        source_run_id=source_run_id,
        source_git_sha=source_git_sha,
        default_policy="none_guard",
        experiment_policy="threshold",
        experiment_gate_label=THRESHOLD_EXPERIMENT_GATE_LABEL,
        r55_gate_passed=bool(gate_info["passed"]),
        r55_deployed_policy=str(gate_info["deployed_policy"]),
        threshold_params=ThresholdPolicyParams(
            p_ac_threshold=float(thr_raw["p_ac_threshold"]),
            min_failures_to_hint=int(thr_raw["min_failures_to_hint"]),
            max_hint_level=int(thr_raw["max_hint_level"]),
        ),
        pedagogical_guard=PedagogicalGuardParams(
            enabled=bool(guard_raw["enabled"]),
            cap_by_meaningful_failures=bool(guard_raw["cap_by_meaningful_failures"]),
            high_ac_threshold=float(guard_raw["high_ac_threshold"]),
            high_ac_max_hint=int(guard_raw["high_ac_max_hint"]),
            heuristic_k=int(guard_raw["heuristic_k"]),
        ),
        scenario_model=deploy_model,
        bin_spec=OnlineBinSpec(
            ability_edges=tuple(float(v) for v in bs_raw["ability_edges"]),
            difficulty_edges=tuple(float(v) for v in bs_raw["difficulty_edges"]),
            n_failure_bins=int(bs_raw["n_failure_bins"]),
            n_progress_bins=int(bs_raw["n_progress_bins"]),
            source_split=str(bs_raw.get("source_split", "rl_train")),
        ),
        val_selection_freeze_sha256=freeze.sha256(),
        offline_weights_note=OFFLINE_WEIGHTS_EXPLANATION,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    freeze_dst = output_dir / "val_selection_freeze.json"
    freeze.write_frozen_file(freeze_dst)

    deploy_dst = output_dir / "deployment_artifact.json"
    deploy_dst.write_text(
        json.dumps(bundle.to_dict(), indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )

    offline_files_meta = dict(src_manifest.get("files_sha256", {}))
    manifest_payload: Json = {
        "schema_version": DEPLOYMENT_SCHEMA_VERSION,
        "policy_version": policy_version,
        "source_run_id": source_run_id,
        "source_git_sha": source_git_sha,
        "deployment_files_sha256": {
            "deployment_artifact.json": file_sha256(deploy_dst),
            "val_selection_freeze.json": file_sha256(freeze_dst),
        },
        "artifact_sha256": bundle.artifact_sha256(),
        "val_selection_freeze_sha256": freeze.sha256(),
        "default_policy": "none_guard",
        "experiment_policy": "threshold",
        "experiment_gate_label": THRESHOLD_EXPERIMENT_GATE_LABEL,
        "offline_analysis_weights_note": OFFLINE_WEIGHTS_EXPLANATION,
        "offline_analysis_files_count": len(offline_files_meta),
        "offline_analysis_files_sha256": offline_files_meta,
    }
    manifest_dst = output_dir / "manifest.json"
    manifest_dst.write_text(
        json.dumps(manifest_payload, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    return bundle, manifest_dst


def load_and_verify_deployment_artifact(
    artifact_dir: Path,
    *,
    expected_freeze_sha256: str | None = None,
    expected_artifact_sha256: str | None = None,
) -> tuple[DeploymentArtifactBundle, ValSelectionFreeze]:
    """Load deployment artifact directory and fail-loud on any SHA-256 or freeze mismatch."""
    deploy_path = artifact_dir / "deployment_artifact.json"
    freeze_path = artifact_dir / "val_selection_freeze.json"
    manifest_path = artifact_dir / "manifest.json"

    if not deploy_path.is_file():
        raise ValueError(f"Missing deployment_artifact.json at {deploy_path}")
    if not freeze_path.is_file():
        raise ValueError(f"Missing val_selection_freeze.json at {freeze_path}")

    freeze = ValSelectionFreeze.load_and_verify_frozen_file(freeze_path)
    deploy_data: Json = json.loads(deploy_path.read_text(encoding="utf-8"))
    bundle = DeploymentArtifactBundle.from_dict(deploy_data)

    if bundle.val_selection_freeze_sha256 != freeze.sha256():
        raise ValueError(
            "Deployment artifact val_selection_freeze_sha256 mismatch: "
            f"{bundle.val_selection_freeze_sha256!r} != {freeze.sha256()!r}"
        )
    if expected_freeze_sha256 is not None and freeze.sha256() != expected_freeze_sha256:
        raise ValueError(
            f"Freeze sha256 mismatch: expected {expected_freeze_sha256!r}, got {freeze.sha256()!r}"
        )
    if (
        expected_artifact_sha256 is not None
        and bundle.artifact_sha256() != expected_artifact_sha256
    ):
        raise ValueError(
            f"Artifact sha256 mismatch: expected {expected_artifact_sha256!r}, "
            f"got {bundle.artifact_sha256()!r}"
        )

    # Verify threshold params match frozen candidate params when candidate was threshold
    if freeze.selected_candidate_method == "threshold":
        fp = freeze.selected_candidate_params
        tp = bundle.threshold_params
        if (
            float(fp["p_ac_threshold"]) != tp.p_ac_threshold
            or int(fp["min_failures_to_hint"]) != tp.min_failures_to_hint
            or int(fp["max_hint_level"]) != tp.max_hint_level
        ):
            raise ValueError(
                "Deployment artifact threshold_params do not match val_selection_freeze.json"
            )

    if manifest_path.is_file():
        manifest: Json = json.loads(manifest_path.read_text(encoding="utf-8"))
        for rel_name, expected_file_sha in dict(
            manifest.get("deployment_files_sha256", {})
        ).items():
            fpath = artifact_dir / str(rel_name)
            if not fpath.is_file():
                raise ValueError(f"Manifest deployment file missing: {fpath}")
            actual_file_sha = file_sha256(fpath)
            if actual_file_sha != str(expected_file_sha):
                raise ValueError(
                    f"Manifest file sha256 mismatch for {rel_name}: "
                    f"expected {expected_file_sha!r}, got {actual_file_sha!r}"
                )

    return bundle, freeze


def load_offline_analysis_weight_file(
    weights_path: Path,
    *,
    expected_sha256: str | None = None,
) -> Json:
    """Load an offline-analysis LinUCB/Q-ext weight JSON (never used in deployment PolicyService)."""
    if not weights_path.is_file():
        raise ValueError(f"Offline weight file not found: {weights_path}")
    actual = file_sha256(weights_path)
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError(
            f"Offline weight sha256 mismatch: expected {expected_sha256!r}, got {actual!r}"
        )
    data: Any = json.loads(weights_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("kind") not in {"linucb", "q-extended"}:
        raise ValueError(f"Invalid offline analysis weight payload in {weights_path}")
    return data


def upload_deployment_artifact_to_hf(
    artifact_dir: Path,
    repo_id: str,
    hub: Hub,
    *,
    branch: str | None = None,
) -> Publication:
    """Verify deployment artifact integrity and publish immutably to a private HF model repo."""
    bundle, _ = load_and_verify_deployment_artifact(artifact_dir)
    pub_branch = branch or f"{bundle.policy_version}-{bundle.artifact_sha256()[:12]}"
    return hub.publish(artifact_dir, repo_id, "model", pub_branch)
