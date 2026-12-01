"""Offline tests for fixed-token attribution and the experiment lifecycle."""

import itertools
import json
import math
from hashlib import sha256
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from gx.adapters.xai_cli import _run
from gx.adapters.xai_cpu import cpu_quota_percent
from gx.adapters.xai_files import FileCheckpoints
from gx.adapters.xai_fixture import CpuFixture
from gx.hintdata.teacher.prompt import TeacherPrompts
from gx.xai.attribution import token_regions
from gx.xai.config import Item, ModelConfig, ProposalConfig, RunConfig, SmokePlan
from gx.xai.lifecycle import XaiRun
from gx.xai.metrics import FaithfulnessEvaluator, PlausibilityEvaluator, bootstrap, mask, random_hit
from gx.xai.prompt import Empty, Placeholder
from gx.xai.propose import propose
from gx.xai.report import report
from gx.xai.scoring import SequenceScorer, SpanError, hint_span

ROOT = Path(__file__).resolve().parents[2]


def item(item_id: str, code: str = "def f(x):\r\n\treturn 0\r\n") -> Item:
    """Build an independent synthetic evaluation sample."""
    return Item.model_validate(
        {
            "item_id": item_id,
            "reference_code": "def f(x):\n\treturn x\n",
            "sample": {
                "sample_id": item_id,
                "problem_id": item_id,
                "source": "CODEFORCES",
                "source_submission_id": "",
                "language": "python",
                "verdict_original": "WA",
                "verdict_regraded": "WA",
                "code": code,
                "statement": "Tính tổng " + "x" * len(code),
                "failing_test": {"input": "2", "expected_output": "2", "actual_output": "0"},
                "references": [],
                "judge": {},
                "regraded_at": "",
                "selection": {},
            },
        }
    )


def fixture_config(tmp_path: Path, items: list[Item], mode: str = "smoke") -> RunConfig:
    """Freeze a CPU fixture run configuration."""
    source = tmp_path / "items.jsonl"
    raw = "\n".join(row.model_dump_json() for row in items).encode()
    source.write_bytes(raw)
    data = yaml.safe_load((ROOT / "configs/xai/accepted-smoke.yaml").read_text(encoding="utf-8"))
    data.update(
        model={
            "model_id": "fixture/tiny-causal",
            "revision": "1" * 40,
            "serving_mode": "cpu_fixture",
            "device": "cpu",
            "dtype": "float32",
            "quantization": "none",
            "adapter": None,
            "local_files_only": True,
        },
        items=source,
        items_sha256=sha256(raw).hexdigest(),
        expected_items=len(items),
        prompt_root=ROOT / "prompts/m2_pilot",
        output=tmp_path / "out",
        mode=mode,
    )
    return RunConfig.model_validate(data)


def test_scorer_compares_with_manual_conditionals() -> None:
    model = CpuFixture(42)
    scorer = SequenceScorer(model)
    raw = ' \n{"nested":{"hint":"other"},"hint":"á \\"!","level":"L2"}'
    start, end, decoded = hint_span(raw)
    assert raw[start:end] == 'á \\"!'
    assert decoded == 'á "!'
    target = scorer.target(model.encode(raw).ids)
    prompt = model.encode("context")
    ids, targets = scorer.sequence(prompt, target)
    hand = []
    for position in targets:
        context = sum(model.embedding[index] for index in ids[:position])
        logits = context @ model.head / math.sqrt(position)
        hand.append(float(logits[ids[position]]) - math.log(sum(math.exp(x) for x in logits)))
    assert scorer.score("context", target) == pytest.approx(sum(hand) / len(hand), abs=1e-6)
    assert model.gradient(ids, targets, len(prompt.ids))[0] != 0


@pytest.mark.parametrize("bad", ['{"hint":"cắt', '{"hint":"a","hint":"b"}', '{"hint":null}'])
def test_bad_hint_span(bad: str) -> None:
    with pytest.raises(SpanError):
        hint_span(bad)


@pytest.mark.parametrize(("size", "total", "pairs"), [(4, 16, 6), (5, 32, 10)])
def test_subset_metrics(size: int, total: int, pairs: int) -> None:
    scores = {bits: float(bits**2) for bits in range(1 << size)}
    assert len(scores) == total
    full = total - 1
    deleted = [
        scores[full] - scores[full ^ mask(pair)] for pair in itertools.combinations(range(size), 2)
    ]
    assert len(deleted) == pairs
    evaluator = FaithfulnessEvaluator(scores, size)
    assert evaluator.random().comprehensiveness[1] == pytest.approx(sum(deleted) / pairs)
    permutations = [evaluator.ranked(order) for order in itertools.permutations(range(size))]
    for k in range(size + 1):
        observed = sum(row.insertion[k] for row in permutations) / len(permutations)
        assert evaluator.random().insertion[k] == pytest.approx(observed)


def test_random_plausibility() -> None:
    for k in (1, 3, 5):
        permutations = tuple(itertools.permutations(range(5)))
        expected = sum(bool(set(order[:k]) & {0, 1}) for order in permutations) / len(permutations)
        assert random_hit(5, 2, k) == pytest.approx(expected)
    hits = PlausibilityEvaluator().evaluate([1, 2, 3, 4, 5], {3, 5})
    assert not hits.hit1 and hits.hit3 and hits.reciprocal_rank == 1 / 3


@pytest.mark.parametrize("sep", ["\r\n", "\n"])
def test_resume_and_immutable_diagnosis(tmp_path: Path, sep: str) -> None:
    sample = item("fixed", sep.join(["def f(x):", "\treturn 0", ""]))
    config = fixture_config(tmp_path, [sample], "full")
    model = CpuFixture(42)
    prompts = TeacherPrompts(config.prompt_root, config.prompt_version)
    store = FileCheckpoints(config.output)
    runner = XaiRun(config, store, model, prompts, "run", "a" * 64)
    original = runner.generate(sample)
    store.save_original(original)
    prompt = runner._prompt(sample, original.diagnosis_ids)
    canonical = model.render(prompts.build(sample.sample, "L2", prompt.diagnosis, prompt.issue))
    assert prompt.render().encode() == canonical.encode()
    assert sha256(canonical.encode()).hexdigest() == original.prompt_sha256
    assert "<diagnostic_record>\n\n</diagnostic_record>" in prompt.intervene(["diagnosis"], Empty())
    altered = prompt.intervene(["test"], Placeholder("[hidden]"))
    assert "input:\n[hidden]\nexpected_output:" in altered
    assert prompt.diagnosis in altered
    assert prompt.diagnosis in prompt.hide_lines([2], "# hidden")

    rendered = prompt.regions()
    encoding = model.encode(rendered.text)
    tokens = token_regions(encoding.offsets, rendered.regions)
    tab = rendered.text.index("\treturn")
    assert {
        region.line
        for offset, region in zip(encoding.offsets, tokens, strict=True)
        if offset.start == tab and region is not None
    } == {2}

    outcome = runner.run([sample], {}, None)
    assert runner.run([sample], {}, None) == outcome
    assert model.generated == 2
    result = report({sample.item_id: sample}, outcome, {}, config)
    assert result["code_diagnosis_deletion"]
    scores = outcome.groups[0].scores
    assert scores is not None and len(scores.scores) == 32 and scores.joint is not None
    assert scores.joint.code_and_diagnosis == scores.scores[31] - scores.scores[13]


def test_cpu_smoke(tmp_path: Path) -> None:
    items = [item(str(n), "def f(x):\n" + "\tx += 0\n" * n + "\treturn 0\n") for n in (1, 3, 6)]
    config = fixture_config(tmp_path, items)
    _run(config)
    manifest = json.loads((config.output / "manifest.json").read_text(encoding="utf-8"))
    assert "cpu_quota_percent" in manifest
    assert manifest["counts"]["group_ok"] == 3
    assert manifest["counts"]["code_ok"] == 3
    assert manifest["combinations_per_item"] == 32
    assert manifest["random_pairs_per_item"] == 10
    smoke = json.loads((config.output / "smoke_plan.json").read_text(encoding="utf-8"))
    assert len(smoke["samples"]) == 3 and all(
        measurement[0]["forwards"] > 32 for measurement in smoke["samples"].values()
    )


def test_proposals_only_use_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from gx.adapters.xai_cli import main

    sample = item("candidate")
    config = fixture_config(tmp_path, [sample], "full")
    config.output.mkdir()
    (config.output / "report.json").write_text("invalid attribution JSON", encoding="utf-8")
    path = tmp_path / "proposal.yaml"
    payload = config.model_dump(mode="json")
    payload["model"] = {"model_id": None, "revision": None, "adapter": None}
    path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["gx-xai", "propose", "--config", str(path)])
    main()
    output = (config.output / "bug_lines.proposed.jsonl").read_text(encoding="utf-8")
    assert json.loads(output) == propose(sample, config.proposal).model_dump()
    assert propose(sample, config.proposal).lines == [2]
    assert propose(sample, config.proposal).status == "proposed"


def test_budget_preserves_four_group_primary_phase(tmp_path: Path) -> None:
    """The smoke decision cuts code but keeps every configured group subset."""
    sample = item("budget")
    config = fixture_config(tmp_path, [sample], "full").model_copy(
        update={"groups": ("statement", "code", "test", "level")}
    )
    model = CpuFixture(42)
    store = FileCheckpoints(config.output)
    prompts = TeacherPrompts(config.prompt_root, config.prompt_version)
    runner = XaiRun(config, store, model, prompts, "run", "a" * 64)
    plan = SmokePlan(
        fingerprint="run", group_hours=1.0, total_hours=2.1, run_code=False, samples={}
    )
    outcome = runner.run([sample], {}, plan)
    assert not outcome.code
    assert outcome.groups[0].scores is not None
    assert len(outcome.groups[0].scores.scores) == 16
    assert report({sample.item_id: sample}, outcome, {}, config)["code_skipped_for_budget"]


def test_proposal_uses_diff_at_threshold() -> None:
    sample = item("diff", "a\nb\nc\nwrong\nextra")
    sample = sample.model_copy(update={"reference_code": " a\nb\nc\nfixed\nright"})
    proposal = propose(sample, ProposalConfig())
    assert proposal.ratio == 0.6
    assert proposal.method == "diff"
    assert proposal.lines == [4, 5]
    assert proposal.reason


def test_proposal_uses_test_evidence_for_unrelated_reference() -> None:
    sample = item("test", "constant = 2\nvalue = 20\nreturn(0)\nunrelated()")
    proposal = propose(sample, ProposalConfig())
    assert proposal.ratio < 0.6
    assert proposal.method == "test"
    assert proposal.lines == [3, 1]


def test_proposal_requests_manual_review_without_evidence() -> None:
    proposal = propose(item("manual", "a = 20\nreturn 100"), ProposalConfig())
    assert proposal.method == proposal.status == "needs_manual"
    assert proposal.lines == []
    assert proposal.reason


@pytest.mark.parametrize("limit", [3, 5])
def test_proposal_caps_ranked_lines(limit: int) -> None:
    sample = item("cap", "\n".join([f"x{i} = 2" for i in range(7)] + ["return 0"]))
    proposal = propose(sample, ProposalConfig(max_lines=limit))
    assert proposal.lines == [8, *range(1, limit)]


def test_bootstrap_is_exactly_repeatable_with_same_seed() -> None:
    values = [-0.25, 0.1, 0.2, 0.75, 1.5, 2.0]
    first = bootstrap(values, 10_000, seed=42)
    second = bootstrap(values, 10_000, seed=42)
    assert first == second
    center, low, high = first
    assert low < center < high


def test_cpu_quota_reads_current_cgroup(tmp_path: Path) -> None:
    membership = tmp_path / "membership"
    root = tmp_path / "cgroup"
    cgroup = root / "user.slice" / "run-test.scope"
    cgroup.mkdir(parents=True)
    membership.write_text("0::/user.slice/run-test.scope\n", encoding="utf-8")
    limit = cgroup / "cpu.max"
    limit.write_text("250000 100000\n", encoding="utf-8")
    assert cpu_quota_percent(membership, root) == 250.0
    limit.write_text("max 100000\n", encoding="utf-8")
    assert cpu_quota_percent(membership, root) is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model_id", None),
        ("model_id", " "),
        ("revision", None),
        ("adapter", None),
        ("adapter", " "),
    ],
)
def test_transformers_requires_selected_assets(field: str, value: object) -> None:
    payload: dict[str, object] = {
        "model_id": "org/selected",
        "revision": "a" * 40,
        "device": "cpu",
        "serving_mode": "transformers",
        "dtype": "float32",
        "quantization": "none",
        "adapter": "runs/xai/inputs/accepted-adapter",
        "local_files_only": True,
    }
    payload[field] = value
    with pytest.raises(ValueError, match=field):
        ModelConfig.model_validate(payload)


@pytest.mark.parametrize(
    ("dataset_revision", "expected_items", "need_manifest"),
    [
        ("7c93f211f800fd2e977dc5d9465a1660099a8ddd", 3, True),
        ("7c93f211f800fd2e977dc5d9465a1660099a8ddd", 36, True),
        ("7c93f211f800fd2e977dc5d9465a1660099a8ddd", 40, False),
        ("71e7e7fb008439351a322fdcfbef957c1539dffd", 36, False),
    ],
)
def test_transformers_accepts_filtered_eval_population(
    tmp_path: Path, dataset_revision: str, expected_items: int, need_manifest: bool
) -> None:
    data = yaml.safe_load((ROOT / "configs/xai/accepted-smoke.yaml").read_text(encoding="utf-8"))
    data.update(
        model={
            "model_id": "org/selected",
            "revision": "a" * 40,
            "serving_mode": "transformers",
            "device": "cpu",
            "dtype": "float32",
            "quantization": "none",
            "adapter": str(tmp_path / "adapter"),
            "local_files_only": True,
        },
        dataset_revision=dataset_revision,
        items=tmp_path / "items.jsonl",
        items_sha256="0" * 64,
        expected_items=expected_items,
        prepare_manifest=tmp_path / "prepare.json" if need_manifest else None,
        prompt_root=ROOT / "prompts/m2_pilot",
        output=tmp_path / "out",
    )
    config = RunConfig.model_validate(data)
    assert config.dataset_revision == dataset_revision
    assert config.expected_items == expected_items


@pytest.mark.parametrize(
    ("overrides", "pattern"),
    [
        (
            {
                "dataset_revision": "7c93f211f800fd2e977dc5d9465a1660099a8ddd",
                "expected_items": 2,
                "prepare_manifest": "prep.json",
            },
            "eval-hint-v1",
        ),
        (
            {
                "dataset_revision": "7c93f211f800fd2e977dc5d9465a1660099a8ddd",
                "expected_items": 41,
                "prepare_manifest": "prep.json",
            },
            "eval-hint-v1",
        ),
        (
            {
                "dataset_revision": "71e7e7fb008439351a322fdcfbef957c1539dffd",
                "expected_items": 35,
                "prepare_manifest": "prep.json",
            },
            "eval-hint-v1",
        ),
        (
            {
                "dataset_revision": "71e7e7fb008439351a322fdcfbef957c1539dffd",
                "expected_items": 40,
                "prepare_manifest": "prep.json",
            },
            "eval-hint-v1",
        ),
        ({"dataset_revision": "0" * 40}, "whitelisted"),
        (
            {
                "dataset_revision": "7c93f211f800fd2e977dc5d9465a1660099a8ddd",
                "expected_items": 36,
                "prepare_manifest": None,
            },
            "prepare_manifest",
        ),
        (
            {
                "dataset_revision": "71e7e7fb008439351a322fdcfbef957c1539dffd",
                "mode": "full",
                "expected_items": 36,
                "prepare_manifest": None,
            },
            "prepare_manifest",
        ),
    ],
)
def test_transformers_rejects_invalid_eval_population(
    tmp_path: Path, overrides: dict[str, object], pattern: str
) -> None:
    data = yaml.safe_load((ROOT / "configs/xai/accepted-smoke.yaml").read_text(encoding="utf-8"))
    data.update(
        model={
            "model_id": "org/selected",
            "revision": "a" * 40,
            "serving_mode": "transformers",
            "device": "cpu",
            "dtype": "float32",
            "quantization": "none",
            "adapter": str(tmp_path / "adapter"),
            "local_files_only": True,
        },
        items=tmp_path / "items.jsonl",
        items_sha256="0" * 64,
        prompt_root=ROOT / "prompts/m2_pilot",
        output=tmp_path / "out",
        **overrides,
    )
    with pytest.raises(ValueError, match=pattern):
        RunConfig.model_validate(data)


def test_prepare_excludes_rejudged_ac_and_validates_evidence(tmp_path: Path) -> None:
    from gx.adapters.xai_files import read_rows
    from gx.adapters.xai_prepare import PrepareConfig, prepare
    from gx.framework.paths import safe_filename_component
    from gx.modules.m2_pilot.prompts import ProblemEvidence
    from gx.xai.config import PrepareManifest

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    evidence_dir = tmp_path / "evidence"
    evidence_dir.mkdir()
    problems = [
        {
            "id": f"100/{i}",
            "contest_id": "100",
            "contest_start": 1_700_000_000,
            "rating": 1200,
            "time_limit": 2.0,
            "memory_limit": 256,
            "source_split": "test",
            "language": "python",
            "statement": f"Problem {i}",
            "accepted_code": "print(input())\n",
            "incorrect_code": "print(0)\n",
            "submission_id": f"sub-{i}",
            "verdict": "WA",
            "failing_test": {"input": "1\r\n", "output": "1\r\n"},
            "tests": [{"input": "1\r\n", "output": "1\r\n"}],
        }
        for i in range(40)
    ]
    raw_problems = json.dumps(problems).encode("utf-8")
    (snapshot / "problems.json").write_bytes(raw_problems)
    problems_sha = sha256(raw_problems).hexdigest()

    for i, prob in enumerate(problems):
        pid = str(prob["id"])
        rejudged = "AC" if i < 5 else ("RE" if i < 7 else "WA")
        failing_input = "1\r\n" if i == 7 else "1\n"
        evidence = ProblemEvidence(
            problem_id=pid,
            dataset_verdict="WA",
            rejudged_verdict=rejudged,
            failing_input=failing_input,
            expected_output="1\r\n",
            actual_output="" if rejudged != "WA" else "0\n",
            mismatch=(rejudged != "WA"),
        )
        (evidence_dir / f"{safe_filename_component(pid)}.json").write_text(
            evidence.model_dump_json(), encoding="utf-8"
        )

    # Official prepare (mode='full', default) rejects implicit exclude_ac or expected_items.
    with pytest.raises(ValueError, match="Official prepare"):
        PrepareConfig(
            snapshot=snapshot,
            problems_sha256=problems_sha,
            evidence_dir=evidence_dir,
            output=tmp_path / "implicit.jsonl",
        )
    with pytest.raises(ValueError, match="Official prepare"):
        PrepareConfig(
            snapshot=snapshot,
            problems_sha256=problems_sha,
            evidence_dir=evidence_dir,
            output=tmp_path / "no_expected.jsonl",
            exclude_ac=True,
        )

    # Smoke mode permits implicit defaults.
    smoke_output = tmp_path / "smoke_items.jsonl"
    smoke_result = prepare(
        PrepareConfig(
            snapshot=snapshot,
            problems_sha256=problems_sha,
            evidence_dir=evidence_dir,
            output=smoke_output,
            mode="smoke",
        )
    )
    assert smoke_result.count == 35
    assert smoke_output.with_suffix(".prepare.json").is_file()

    # Official mode requires explicit exclude_ac and expected_items = n, and persists manifest.
    output = tmp_path / "items.jsonl"
    manifest_file = tmp_path / "prepare.json"
    result = prepare(
        PrepareConfig(
            snapshot=snapshot,
            problems_sha256=problems_sha,
            evidence_dir=evidence_dir,
            output=output,
            manifest=manifest_file,
            mode="full",
            exclude_ac=True,
            expected_items=35,
        )
    )
    assert result.count == 35
    assert result.excluded_ac == tuple(f"100/{i}" for i in range(5))
    assert result.verdict_mismatches == 7
    persisted = PrepareManifest.model_validate_json(manifest_file.read_text(encoding="utf-8"))
    assert persisted == result
    rows = {row.item_id: row for row in read_rows(output, Item)}
    assert len(rows) == 35
    assert "100/0" not in rows
    assert rows["100/5"].sample.verdict_regraded == "RE"
    assert rows["100/6"].sample.failing_test.input == "1\n"
    # Verify XAI reads evidence verbatim without re-normalizing CR.
    assert rows["100/7"].sample.failing_test.input == "1\r\n"

    with pytest.raises(ValueError, match="Expected 36 prepared items"):
        prepare(
            PrepareConfig(
                snapshot=snapshot,
                problems_sha256=problems_sha,
                evidence_dir=evidence_dir,
                output=tmp_path / "bad_count.jsonl",
                mode="full",
                exclude_ac=True,
                expected_items=36,
            )
        )

    with pytest.raises(ValueError, match="exclude_ac=true"):
        prepare(
            PrepareConfig(
                snapshot=snapshot,
                problems_sha256=problems_sha,
                evidence_dir=evidence_dir,
                output=tmp_path / "no_exclude.jsonl",
                mode="full",
                exclude_ac=False,
                expected_items=40,
            )
        )

    bad_dir = tmp_path / "bad_evidence"
    bad_dir.mkdir()
    for path in evidence_dir.glob("*.json"):
        (bad_dir / path.name).write_bytes(path.read_bytes())
    corrupted = ProblemEvidence(
        problem_id="100/5",
        dataset_verdict="WA",
        rejudged_verdict="RE",
        failing_input="1\n",
        expected_output="1\r\n",
        actual_output="",
        mismatch=False,
    )
    (bad_dir / f"{safe_filename_component('100/5')}.json").write_text(
        corrupted.model_dump_json(), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Evidence lineage mismatch"):
        prepare(
            PrepareConfig(
                snapshot=snapshot,
                problems_sha256=problems_sha,
                evidence_dir=bad_dir,
                output=tmp_path / "corrupted.jsonl",
                mode="smoke",
            )
        )

    wrong_verdict = ProblemEvidence(
        problem_id="100/5",
        dataset_verdict="TLE",
        rejudged_verdict="TLE",
        failing_input="1\n",
        expected_output="1\r\n",
        actual_output="",
        mismatch=False,
    )
    (bad_dir / f"{safe_filename_component('100/5')}.json").write_text(
        wrong_verdict.model_dump_json(), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Evidence lineage mismatch"):
        prepare(
            PrepareConfig(
                snapshot=snapshot,
                problems_sha256=problems_sha,
                evidence_dir=bad_dir,
                output=tmp_path / "wrong_dataset_verdict.jsonl",
                mode="smoke",
            )
        )


def test_run_manifest_records_excluded_ac_and_verdict_mismatches(tmp_path: Path) -> None:
    from gx.xai.config import PrepareManifest

    items = [item(str(n), "def f(x):\n" + "\tx += 0\n" * n + "\treturn 0\n") for n in (1, 3, 6)]
    items[0] = items[0].model_copy(
        update={"sample": items[0].sample.model_copy(update={"verdict_regraded": "RE"})}
    )
    base_config = fixture_config(tmp_path, items)
    prep_path = tmp_path / "eval-hint-v1.prepare.json"
    prep = PrepareManifest(
        problems_sha256="b" * 64,
        items_sha256=base_config.items_sha256,
        count=3,
        exclude_ac=True,
        excluded_ac=("100/0", "100/1"),
        verdict_mismatches=3,
    )
    prep_path.write_text(prep.model_dump_json(indent=2), encoding="utf-8")
    config = base_config.model_copy(update={"prepare_manifest": prep_path})
    _run(config)
    manifest = json.loads((config.output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["excluded_ac"] == ["100/0", "100/1"]
    assert manifest["verdict_mismatches"] == 3
    assert manifest["prepare_manifest"]["items_sha256"] == config.items_sha256
    assert manifest["input_sha256"]["prepare_manifest"] is not None

    bad_prep = tmp_path / "bad.prepare.json"
    bad_prep.write_text(
        prep.model_copy(update={"items_sha256": "c" * 64}).model_dump_json(), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Prepare manifest"):
        _run(
            base_config.model_copy(update={"prepare_manifest": bad_prep, "output": tmp_path / "x"})
        )


def test_diagnosis_group_includes_target_issue_for_occlusion_and_grad_input(tmp_path: Path) -> None:
    sample = item("diag-issue", "def f(x):\n\treturn 0\n")
    config = fixture_config(tmp_path, [sample], "full")
    model = CpuFixture(42)
    prompts = TeacherPrompts(config.prompt_root, config.prompt_version)
    store = FileCheckpoints(config.output)
    runner = XaiRun(config, store, model, prompts, "run", "a" * 64)
    original = runner.generate(sample)
    store.save_original(original)
    prompt = runner._prompt(sample, original.diagnosis_ids)

    # (2) Unmasked full prompt stays byte-identical to canonical TeacherPrompts render.
    canonical = model.render(prompts.build(sample.sample, "L2", prompt.diagnosis, prompt.issue))
    assert prompt.render().encode("utf-8") == canonical.encode("utf-8")
    assert sha256(prompt.render().encode("utf-8")).hexdigest() == original.prompt_sha256
    assert f"<target_issue>\n{prompt.issue}\n</target_issue>" in prompt.render()

    # (1) Hiding diagnosis replaces both <target_issue> and <diagnostic_record>.
    masked = prompt.intervene(["diagnosis"], Placeholder("[Nội dung được ẩn]"))
    assert "<target_issue>\n[Nội dung được ẩn]\n</target_issue>" in masked
    assert "<diagnostic_record>\n[Nội dung được ẩn]\n</diagnostic_record>" in masked
    assert prompt.issue not in masked
    emptied = prompt.intervene(["diagnosis"], Empty())
    assert "<target_issue>\n\n</target_issue>" in emptied
    assert "<diagnostic_record>\n\n</diagnostic_record>" in emptied

    # (3) Tokens inside <target_issue> map to Region(group="diagnosis") for grad×input.
    rendered = prompt.regions()
    assert rendered.text.encode("utf-8") == canonical.encode("utf-8")
    issue_start = rendered.text.index(f"<target_issue>\n{prompt.issue}") + len("<target_issue>\n")
    issue_end = issue_start + len(prompt.issue)
    encoding = model.encode(rendered.text)
    assigned = token_regions(encoding.offsets, rendered.regions)
    issue_groups = {
        region.group if region is not None else None
        for offset, region in zip(encoding.offsets, assigned, strict=True)
        if offset.overlap(issue_start, issue_end) > 0
    }
    assert issue_groups == {"diagnosis"}

    # (4) Full 5-group evaluation still produces 32 subsets and joint {code, diagnosis} deletion.
    outcome = runner.run([sample], {}, None)
    row = outcome.groups[0]
    assert row.status == "ok" and row.scores is not None and row.methods is not None
    assert len(row.scores.scores) == 32
    assert row.scores.joint is not None
    assert row.scores.joint.code_and_diagnosis == row.scores.scores[31] - row.scores.scores[13]
    assert row.methods["grad_x_input"]["diagnosis"].tokens > len(model.encode(prompt.diagnosis).ids)


def test_prepare_accepts_36_item_v11_snapshot(tmp_path: Path) -> None:
    from gx.adapters.xai_prepare import PrepareConfig, prepare
    from gx.framework.paths import safe_filename_component
    from gx.modules.m2_pilot.prompts import ProblemEvidence

    snapshot = tmp_path / "v11"
    snapshot.mkdir()
    evidence_dir = tmp_path / "evidence"
    evidence_dir.mkdir()
    problems = [
        {
            "id": f"200/{i}",
            "contest_id": "200",
            "contest_start": 1_700_000_000,
            "rating": 1200,
            "time_limit": 2.0,
            "memory_limit": 256,
            "source_split": "test",
            "language": "python",
            "statement": f"Problem {i}",
            "accepted_code": "print(input())\n",
            "incorrect_code": "print(0)\n",
            "submission_id": f"sub-{i}",
            "verdict": "WA",
            "failing_test": {"input": "1\r\n", "output": "1\r\n"},
            "tests": [{"input": "1\r\n", "output": "1\r\n"}],
        }
        for i in range(36)
    ]
    raw = json.dumps(problems).encode("utf-8")
    (snapshot / "problems.json").write_bytes(raw)
    problems_sha = sha256(raw).hexdigest()
    for prob in problems:
        pid = str(prob["id"])
        evidence = ProblemEvidence(
            problem_id=pid,
            dataset_verdict="WA",
            rejudged_verdict="WA",
            failing_input="1\r\n",
            expected_output="1\r\n",
            actual_output="0\n",
            mismatch=False,
        )
        (evidence_dir / f"{safe_filename_component(pid)}.json").write_text(
            evidence.model_dump_json(), encoding="utf-8"
        )
    output = tmp_path / "eval-hint-v1.1-crlf.items.jsonl"
    result = prepare(
        PrepareConfig(
            snapshot=snapshot,
            problems_sha256=problems_sha,
            evidence_dir=evidence_dir,
            output=output,
            mode="full",
            exclude_ac=True,
            expected_items=36,
        )
    )
    assert result.count == 36
    assert result.excluded_ac == ()
    assert result.verdict_mismatches == 0
    assert output.with_suffix(".prepare.json").is_file()


@pytest.mark.parametrize("filename", ["accepted-smoke.yaml", "accepted-full.yaml"])
def test_accepted_xai_yamls_pin_sealion_27b_nf4(filename: str) -> None:
    payload = yaml.safe_load((ROOT / "configs/xai" / filename).read_text(encoding="utf-8"))
    config = RunConfig.model_validate(payload)
    assert config.model.model_id == "aisingapore/Qwen-SEA-LION-v4.5-27B-IT"
    assert config.model.revision == "544e416f68a5700c7577547ad48e351e7d294116"
    assert config.model.quantization == "nf4"
    assert config.model.dtype == "bfloat16"
    assert config.model.adapter == Path(
        "/mnt/thanhkhoi/gx-m2-sweep/train-sealion-27b-qlora-run1/final_adapter"
    )
    assert config.dataset_revision == "71e7e7fb008439351a322fdcfbef957c1539dffd"
    assert config.expected_items == 36


def test_transformers_runtime_enables_nf4_double_quant_and_grad_checkpointing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from types import SimpleNamespace

    from gx.adapters import xai_hf

    captured: dict[str, object] = {}

    class FakeLayer:
        def __init__(self) -> None:
            self.gradient_checkpointing = False
            self._gradient_checkpointing_func: object = None
            self.training = False

    class FakeEmbedding:
        pass

    class FakeBase:
        supports_gradient_checkpointing = True

        def forward(self, input_ids: object, logits_to_keep: object = None) -> object:
            return None

    class FakePeft:
        active_adapters = ("default",)

        def __init__(self) -> None:
            self.layer = FakeLayer()
            self.gc_kwargs: dict[str, object] | None = None

        def get_model_status(self) -> object:
            return SimpleNamespace(enabled=True)

        def get_input_embeddings(self) -> FakeEmbedding:
            return FakeEmbedding()

        def gradient_checkpointing_enable(
            self, gradient_checkpointing_kwargs: dict[str, object] | None = None
        ) -> None:
            self.gc_kwargs = gradient_checkpointing_kwargs
            self.layer.gradient_checkpointing = True
            self.layer._gradient_checkpointing_func = lambda fn, *args: fn(*args)

        def modules(self) -> list[object]:
            return [self, self.layer]

        def requires_grad_(self, flag: bool) -> None:
            captured["requires_grad"] = flag

        def eval(self) -> None:
            self.layer.training = False

    fake_peft_model = FakePeft()

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: object) -> object:
            return SimpleNamespace(is_fast=True, chat_template="tpl")

    class FakeAutoConfig:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: object) -> object:
            return SimpleNamespace(architectures=())

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(model_id: str, **kwargs: object) -> FakeBase:
            captured["from_pretrained_kwargs"] = kwargs
            return FakeBase()

    class FakeBnbConfig:
        def __init__(self, **kwargs: object) -> None:
            captured["bnb_kwargs"] = kwargs

    fake_torch = SimpleNamespace(
        bfloat16="bf16",
        manual_seed=lambda seed: None,
        nn=SimpleNamespace(Module=FakeEmbedding),
    )
    fake_hf = SimpleNamespace(
        AutoTokenizer=FakeAutoTokenizer,
        AutoConfig=FakeAutoConfig,
        AutoModelForCausalLM=FakeAutoModel,
        BitsAndBytesConfig=FakeBnbConfig,
    )
    fake_peft = SimpleNamespace(
        PeftModel=SimpleNamespace(
            from_pretrained=lambda base, adapter, is_trainable: fake_peft_model
        )
    )
    modules = {"torch": fake_torch, "transformers": fake_hf, "peft": fake_peft}
    monkeypatch.setattr(xai_hf, "import_module", lambda name: modules[name])

    runtime = xai_hf.TransformersRuntime(
        ModelConfig(
            model_id="aisingapore/Qwen-SEA-LION-v4.5-27B-IT",
            revision="544e416f68a5700c7577547ad48e351e7d294116",
            serving_mode="transformers",
            device="cuda",
            dtype="bfloat16",
            quantization="nf4",
            adapter=tmp_path / "adapter",
            local_files_only=True,
        ),
        seed=42,
        max_context=8192,
    )
    assert captured["bnb_kwargs"] == {
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_use_double_quant": True,
        "bnb_4bit_compute_dtype": "bf16",
    }
    assert fake_peft_model.gc_kwargs == {"use_reentrant": False}
    assert runtime._checkpoint_layers == (fake_peft_model.layer,)
    assert not fake_peft_model.layer.training


def test_run_config_gpu_hours_ceiling() -> None:
    payload = yaml.safe_load((ROOT / "configs/xai/accepted-full.yaml").read_text(encoding="utf-8"))
    allowed = RunConfig.model_validate({**payload, "gpu_hours": 3.5})
    assert allowed.gpu_hours == 3.5
    with pytest.raises(ValidationError):
        RunConfig.model_validate({**payload, "gpu_hours": 3.51})


def test_hint_span_supports_markdown_json_fence() -> None:
    fenced = (
        '```json\n{"status":"ok","level":"L2","hint":"Kiểm tra điều kiện dừng ở dòng 11."}\n```'
    )
    start, end, hint = hint_span(fenced)
    assert hint == "Kiểm tra điều kiện dừng ở dòng 11."
    assert fenced[start:end] == hint
    plain_fence = '```\n{"status":"ok","level":"L2","hint":"abc"}\n```'
    p_start, p_end, p_hint = hint_span(plain_fence)
    assert plain_fence[p_start:p_end] == p_hint == "abc"
    with pytest.raises(SpanError):
        hint_span('```json\n{"status":"ok","hint":"unclosed"}')
    with pytest.raises(SpanError):
        hint_span('```json\n{"hint":"a","hint":"b"}\n```')


def test_smoke_plan_interpolates_skewed_item_lengths(tmp_path: Path) -> None:
    from gx.xai.config import Telemetry

    samples_items = [item(f"p{i}") for i in range(36)]
    config = fixture_config(tmp_path, samples_items, "smoke").model_copy(update={"gpu_hours": 3.5})
    lengths = {f"p{i}": (550 if i == 0 else 1028 if i < 35 else 8106) for i in range(36)}
    runner = XaiRun(
        config,
        FileCheckpoints(config.output),
        CpuFixture(42),
        TeacherPrompts(config.prompt_root, config.prompt_version),
        "fp",
        "r" * 64,
        lengths,
    )
    plan = runner._plan(
        {
            "p0": (
                Telemetry(seconds=92.5, forwards=241, peak_vram_bytes=0),
                Telemetry(seconds=56.4, forwards=44, peak_vram_bytes=0),
            ),
            "p18": (
                Telemetry(seconds=107.0, forwards=244, peak_vram_bytes=0),
                Telemetry(seconds=75.9, forwards=44, peak_vram_bytes=0),
            ),
            "p35": (
                Telemetry(seconds=347.8, forwards=228, peak_vram_bytes=0),
                Telemetry(seconds=512.1, forwards=52, peak_vram_bytes=0),
            ),
        }
    )
    assert plan.group_hours < 2.0
    assert plan.total_hours < 3.0
    assert plan.run_code is True
