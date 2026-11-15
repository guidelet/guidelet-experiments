"""Read-only leaderboard builder with paired bootstrap 95% CI and Markdown/JSON export."""

import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from gx.data import canonical_hash
from gx.ports import Hub, Json, MetadataUnavailable, Metrics, RunRecord, Storage, TrackingStore

__all__ = [
    "BOOTSTRAP_RESAMPLES",
    "DEFAULT_BOOTSTRAP_SEED",
    "ELIGIBLE_RUN_KINDS",
    "LeaderboardEntry",
    "LeaderboardGroup",
    "PairedBootstrapResult",
    "build_leaderboard",
    "export_leaderboard",
    "paired_bootstrap_ci",
    "render_leaderboard_markdown",
]

ELIGIBLE_RUN_KINDS: frozenset[str] = frozenset({"baseline", "finetune"})
BOOTSTRAP_RESAMPLES = 10_000
DEFAULT_BOOTSTRAP_SEED = 42


@dataclass(frozen=True)
class PairedBootstrapResult:
    mean_diff: float
    ci_low: float
    ci_high: float
    resamples: int
    seed: int
    n_pairs: int
    significantly_better: bool
    significant_diff: bool
    verdict: str


@dataclass(frozen=True)
class LeaderboardEntry:
    rank: int
    run_id: str
    module: str
    model_id: str
    revision: str
    run_kind: str
    primary_metric_name: str
    primary_metric_value: float
    latency_seconds: float | None
    dataset_repo: str
    dataset_revision: str
    generation_signature: str
    comparison: PairedBootstrapResult | None


@dataclass(frozen=True)
class LeaderboardGroup:
    module: str
    primary_metric: str
    dataset_repo: str
    dataset_revision: str
    generation_signature: str
    reference_run_id: str | None
    entries: tuple[LeaderboardEntry, ...]


def _resample_means(diffs: list[float], resamples: int, seed: int) -> list[float]:
    n = len(diffs)
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(resamples):
        sample_sum = sum(diffs[rng.randrange(n)] for _ in range(n))
        means.append(sample_sum / n)
    means.sort()
    return means


def paired_bootstrap_ci(
    candidate_scores: Sequence[float],
    reference_scores: Sequence[float],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> PairedBootstrapResult:
    """Calculates paired bootstrap 95% confidence interval for score differences.

    Nguồn:
        - Phương pháp bootstrap percentile: Efron, B. & Tibshirani, R. J., 1993,
          "An Introduction to the Bootstrap", Chapman & Hall/CRC.
        - Ghép cặp (paired): Ghép cặp theo từng ID bài toán giữa candidate và reference.
        - Quy tắc quyết định (Decision-log B9): Khoảng tin cậy 95% hai phía (phân vị 2.5% và 97.5%).
          Nếu khoảng hoàn toàn nằm trên 0 (ci_low > 0), kết luận "tốt hơn rõ rệt".
          Nếu khoảng hoàn toàn nằm dưới 0 (ci_high < 0), kết luận "kém hơn rõ rệt".
          Nếu khoảng chứa 0, kết luận "không khác biệt rõ rệt" (không áp dụng ngưỡng chênh lệch tối thiểu).

    Cách tính:
        - Tính chênh lệch từng cặp: diffs[i] = candidate_scores[i] - reference_scores[i].
        - Lấy mẫu lại có hoàn lại B = resamples lần vector diffs, tính trung bình mẫu lại.
        - Sắp xếp phân phối trung bình bootstrap và lấy phân vị 2.5% và 97.5%.
    """
    if len(candidate_scores) != len(reference_scores) or not candidate_scores:
        raise ValueError(
            "Paired bootstrap requires non-empty candidate and reference sequences of equal length"
        )
    if resamples < 100:
        raise ValueError("resamples must be >= 100")
    diffs = [float(c) - float(r) for c, r in zip(candidate_scores, reference_scores, strict=True)]
    n = len(diffs)
    observed_mean = sum(diffs) / n
    means = _resample_means(diffs, resamples, seed)
    low_idx = int(0.025 * resamples)
    high_idx = min(resamples - 1, int(0.975 * resamples))
    ci_low, ci_high = means[low_idx], means[high_idx]
    contains_zero = ci_low <= 0.0 <= ci_high
    sig_better = not contains_zero and ci_low > 0.0
    sig_diff = not contains_zero
    if sig_better:
        verdict = "tốt hơn rõ rệt"
    elif not contains_zero and ci_high < 0.0:
        verdict = "kém hơn rõ rệt"
    else:
        verdict = "không khác biệt rõ rệt"
    return PairedBootstrapResult(
        mean_diff=observed_mean,
        ci_low=ci_low,
        ci_high=ci_high,
        resamples=resamples,
        seed=seed,
        n_pairs=n,
        significantly_better=sig_better,
        significant_diff=sig_diff,
        verdict=verdict,
    )


def _extract_problem_scores(
    meta: Json, primary_metric: str
) -> dict[str, float]:
    raw_scores = meta.get("per_problem_scores")
    if isinstance(raw_scores, dict):
        return {str(k): float(v) for k, v in raw_scores.items()}
    raw_rows = meta.get("rows")
    if isinstance(raw_rows, list):
        scores: dict[str, float] = {}
        for idx, item in enumerate(raw_rows):
            if not isinstance(item, dict):
                continue
            pid = str(item.get("id", f"item-{idx:04d}"))
            if primary_metric in item and isinstance(item[primary_metric], (int, float)):
                scores[pid] = float(item[primary_metric])
            elif "verdict" in item:
                scores[pid] = 1.0 if item["verdict"] == "AC" else 0.0
        return scores
    return {}


def _extract_run_context(
    record: RunRecord, meta: Json
) -> tuple[str, str, str, str, str, str, str]:
    cfg = dict(meta.get("config", {})) if isinstance(meta.get("config"), dict) else {}
    run_kind = str(
        record.tags.get("run_kind")
        or record.params.get("run_kind")
        or cfg.get("run_kind")
        or cfg.get("kind")
        or ""
    )
    revision_kind = str(
        record.tags.get("revision_kind")
        or record.params.get("revision_kind")
        or cfg.get("revision_kind")
        or meta.get("revision_kind")
        or ""
    )
    module = str(
        record.tags.get("module")
        or record.params.get("module")
        or cfg.get("module")
        or record.experiment_id
    )
    model_info = dict(meta.get("model", {})) if isinstance(meta.get("model"), dict) else {}
    model_id = str(
        record.tags.get("model_id")
        or cfg.get("model_id")
        or model_info.get("model_id")
        or model_info.get("repo")
        or ""
    )
    revision = str(
        record.tags.get("revision")
        or cfg.get("revision")
        or model_info.get("revision")
        or ""
    )
    ds_info = dict(meta.get("dataset", {})) if isinstance(meta.get("dataset"), dict) else {}
    cfg_ds = dict(cfg.get("dataset", {})) if isinstance(cfg.get("dataset"), dict) else {}
    dataset_repo = str(
        cfg.get("dataset_repo") or ds_info.get("repo") or cfg_ds.get("repo") or ""
    )
    dataset_rev = str(
        cfg.get("dataset_revision") or ds_info.get("revision") or cfg_ds.get("revision") or ""
    )
    baseline_cfg = dict(cfg.get("baseline", {})) if isinstance(cfg.get("baseline"), dict) else {}
    gen_dict = (
        dict(cfg.get("generation", {}))
        if isinstance(cfg.get("generation"), dict) and cfg.get("generation")
        else dict(baseline_cfg.get("generation", {}))
        if isinstance(baseline_cfg.get("generation"), dict)
        else {}
    )
    gen_sig = canonical_hash(gen_dict)[:12]
    return run_kind, revision_kind, module, model_id, revision, f"{dataset_repo}@{dataset_rev}", gen_sig


def _load_candidate_records(
    store: TrackingStore,
    hub: Hub | None = None,
    catalog_repo: str = "guidelet/experiment-runs",
) -> list[tuple[RunRecord, Json]]:
    pairs: list[tuple[RunRecord, Json]] = []
    seen_ids: set[str] = set()
    for run in store.list_runs():
        if run.status != "FINISHED":
            continue
        try:
            meta = store.metadata(run.run_id)
        except MetadataUnavailable:
            meta = {}
        pairs.append((run, meta))
        seen_ids.add(run.run_id)
    if hub is not None:
        snapshot = hub.read_records(catalog_repo)
        for run_id, row in sorted(snapshot.records.items()):
            if run_id in seen_ids or str(row.get("status")) != "FINISHED":
                continue
            cfg = dict(row.get("config", {})) if isinstance(row.get("config"), dict) else {}
            metrics_raw = dict(row.get("metrics", {})) if isinstance(row.get("metrics"), dict) else {}
            metrics: Metrics = {str(k): float(v) for k, v in metrics_raw.items()}
            rec = RunRecord(
                run_id=run_id,
                experiment_id=str(row.get("module", "")),
                status="FINISHED",
                metrics=metrics,
                tags={
                    "run_kind": str(cfg.get("run_kind") or cfg.get("kind") or ""),
                    "revision_kind": str(cfg.get("revision_kind") or ""),
                },
            )
            pairs.append((rec, {"config": cfg}))
    return pairs


def _compare_with_reference(
    candidate_id: str,
    reference_id: str | None,
    scores_by_run: dict[str, dict[str, float]],
    resamples: int,
    seed: int,
) -> PairedBootstrapResult | None:
    if reference_id is None or candidate_id == reference_id:
        return None
    cand_map = scores_by_run.get(candidate_id, {})
    ref_map = scores_by_run.get(reference_id, {})
    common_keys = sorted(cand_map.keys() & ref_map.keys())
    if not common_keys:
        return None
    cand_vec = [cand_map[k] for k in common_keys]
    ref_vec = [ref_map[k] for k in common_keys]
    return paired_bootstrap_ci(cand_vec, ref_vec, resamples=resamples, seed=seed)


CandidateRunTuple = tuple[RunRecord, Json, str, str, str]
GroupKey = tuple[str, str, str]


def _filter_and_group_candidate_runs(
    raw_pairs: Sequence[tuple[RunRecord, Json]],
    module: str,
    primary_metric: str,
) -> tuple[dict[GroupKey, list[CandidateRunTuple]], dict[str, dict[str, float]]]:
    grouped: dict[GroupKey, list[CandidateRunTuple]] = {}
    scores_by_run: dict[str, dict[str, float]] = {}
    for record, meta in raw_pairs:
        run_kind, revision_kind, mod, model_id, revision, ds_key, gen_sig = _extract_run_context(
            record, meta
        )
        if mod != module or run_kind not in ELIGIBLE_RUN_KINDS:
            continue
        if revision_kind != "model_sha":
            continue
        if primary_metric not in record.metrics:
            continue
        ds_repo, ds_rev = ds_key.split("@", 1)
        if not ds_rev:
            continue
        scores_by_run[record.run_id] = _extract_problem_scores(meta, primary_metric)
        grouped.setdefault((ds_repo, ds_rev, gen_sig), []).append(
            (record, meta, run_kind, model_id, revision)
        )
    return grouped, scores_by_run


def _resolve_reference_run_id(
    sorted_items: Sequence[CandidateRunTuple],
    explicit_reference_id: str | None,
) -> str:
    if explicit_reference_id is not None:
        return explicit_reference_id
    baseline_runs = [it[0].run_id for it in sorted_items if it[2] == "baseline"]
    return baseline_runs[-1] if baseline_runs else sorted_items[-1][0].run_id


def _build_group_entries(
    sorted_items: Sequence[CandidateRunTuple],
    *,
    module: str,
    primary_metric: str,
    ref_id: str,
    scores_by_run: dict[str, dict[str, float]],
    resamples: int,
    seed: int,
    ds_repo: str,
    ds_rev: str,
    gen_sig: str,
) -> list[LeaderboardEntry]:
    entries: list[LeaderboardEntry] = []
    for rank, (rec, _meta, rkind, model_id, rev) in enumerate(sorted_items, 1):
        comp = _compare_with_reference(rec.run_id, ref_id, scores_by_run, resamples, seed)
        latency = rec.metrics.get("mean_seconds")
        entries.append(
            LeaderboardEntry(
                rank=rank,
                run_id=rec.run_id,
                module=module,
                model_id=model_id,
                revision=rev,
                run_kind=rkind,
                primary_metric_name=primary_metric,
                primary_metric_value=float(rec.metrics[primary_metric]),
                latency_seconds=float(latency) if latency is not None else None,
                dataset_repo=ds_repo,
                dataset_revision=ds_rev,
                generation_signature=gen_sig,
                comparison=comp,
            )
        )
    return entries


def build_leaderboard(
    store: TrackingStore,
    *,
    module: str,
    primary_metric: str = "pass_at_1",
    reference_run_id: str | None = None,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    hub: Hub | None = None,
) -> list[LeaderboardGroup]:
    raw_pairs = _load_candidate_records(store, hub=hub)
    grouped, scores_by_run = _filter_and_group_candidate_runs(raw_pairs, module, primary_metric)
    groups: list[LeaderboardGroup] = []
    for (ds_repo, ds_rev, gen_sig), items in sorted(grouped.items()):
        sorted_items = sorted(
            items,
            key=lambda it: (-float(it[0].metrics[primary_metric]), it[0].run_id),
        )
        ref_id = _resolve_reference_run_id(sorted_items, reference_run_id)
        entries = _build_group_entries(
            sorted_items,
            module=module,
            primary_metric=primary_metric,
            ref_id=ref_id,
            scores_by_run=scores_by_run,
            resamples=resamples,
            seed=seed,
            ds_repo=ds_repo,
            ds_rev=ds_rev,
            gen_sig=gen_sig,
        )
        groups.append(
            LeaderboardGroup(
                module=module,
                primary_metric=primary_metric,
                dataset_repo=ds_repo,
                dataset_revision=ds_rev,
                generation_signature=gen_sig,
                reference_run_id=ref_id,
                entries=tuple(entries),
            )
        )
    return groups


def render_leaderboard_markdown(groups: Sequence[LeaderboardGroup]) -> str:
    lines: list[str] = ["# Bảng xếp hạng thực nghiệm", ""]
    if not groups:
        lines.append("Chưa có run `baseline` hoặc `finetune` hợp lệ.")
        return "\n".join(lines) + "\n"
    for grp in groups:
        lines.extend(
            [
                f"## Module `{grp.module}` — Dataset `{grp.dataset_repo}@{grp.dataset_revision[:8]}` (gen `{grp.generation_signature}`)",
                "",
                f"Mốc tham chiếu: `{grp.reference_run_id or 'N/A'}` | Metric chính: `{grp.primary_metric}`",
                "",
                f"| Hạng | Run ID | Model | Loại run | `{grp.primary_metric}` | CI 95% chênh lệch (bootstrap ghép cặp) | Kết luận | Latency (s/đề) |",
                "|---:|---|---|---|---:|---|---|---:|",
            ]
        )
        for e in grp.entries:
            ci_str = (
                f"[{e.comparison.ci_low:+.4f}, {e.comparison.ci_high:+.4f}]"
                if e.comparison is not None
                else "mốc tham chiếu"
            )
            verdict_str = e.comparison.verdict if e.comparison is not None else "mốc tham chiếu"
            lat_str = f"{e.latency_seconds:.2f}" if e.latency_seconds is not None else "N/A"
            lines.append(
                f"| {e.rank} | `{e.run_id}` | `{e.model_id}` | `{e.run_kind}` | {e.primary_metric_value:.4f} | {ci_str} | {verdict_str} | {lat_str} |"
            )
        lines.append("")
    return "\n".join(lines)


def _groups_to_json(groups: Sequence[LeaderboardGroup]) -> Json:
    serialized: list[Json] = []
    for grp in groups:
        rows: list[Json] = []
        for e in grp.entries:
            comp_json: Json | None = None
            if e.comparison is not None:
                comp_json = {
                    "mean_diff": e.comparison.mean_diff,
                    "ci_low": e.comparison.ci_low,
                    "ci_high": e.comparison.ci_high,
                    "resamples": e.comparison.resamples,
                    "seed": e.comparison.seed,
                    "n_pairs": e.comparison.n_pairs,
                    "significantly_better": e.comparison.significantly_better,
                    "significant_diff": e.comparison.significant_diff,
                    "verdict": e.comparison.verdict,
                }
            rows.append(
                {
                    "rank": e.rank,
                    "run_id": e.run_id,
                    "module": e.module,
                    "model_id": e.model_id,
                    "revision": e.revision,
                    "run_kind": e.run_kind,
                    "primary_metric_name": e.primary_metric_name,
                    "primary_metric_value": e.primary_metric_value,
                    "latency_seconds": e.latency_seconds,
                    "dataset_repo": e.dataset_repo,
                    "dataset_revision": e.dataset_revision,
                    "generation_signature": e.generation_signature,
                    "comparison": comp_json,
                }
            )
        serialized.append(
            {
                "module": grp.module,
                "primary_metric": grp.primary_metric,
                "dataset_repo": grp.dataset_repo,
                "dataset_revision": grp.dataset_revision,
                "generation_signature": grp.generation_signature,
                "reference_run_id": grp.reference_run_id,
                "entries": rows,
            }
        )
    return {"groups": serialized}


def export_leaderboard(
    groups: Sequence[LeaderboardGroup],
    *,
    markdown_path: Path,
    json_path: Path,
    storage: Storage | None = None,
) -> tuple[Path, Path]:
    md_text = render_leaderboard_markdown(groups)
    payload = _groups_to_json(groups)
    if storage is not None:
        storage.mkdir(markdown_path.parent)
        storage.mkdir(json_path.parent)
        storage.write_text(markdown_path, md_text)
        storage.write_json(json_path, payload)
    else:
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        markdown_path.write_text(md_text, encoding="utf-8")
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return markdown_path, json_path

