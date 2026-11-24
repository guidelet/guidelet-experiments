from pathlib import Path

import yaml

from gx.hintdata.sft.config import Rules
from gx.m2_sweep.plan import Candidate, Candidates, Condition, Sampling, SweepConfig, schedule
from gx.m2_sweep.runner import JsonlResults, Result


def test_schedule_and_resume_keys(tmp_path: Path) -> None:
    policy = Sampling(temperature=0.2, top_p=1, top_k=-1, repetition_penalty=1)
    models = Candidates(
        candidates=[
            Candidate(
                model_id=f"test/{i}",
                revision="a" * 40,
                card="test",
                card_sampling=policy,
                thinking_control="none",
                chat_template_kwargs={},
                output_parser="plain",
                system_role_mode="system",
                max_model_len=8192,
                gpu_memory_utilization=0.5,
            )
            for i in range(9)
        ]
    )
    raw_rules = yaml.safe_load(Path("configs/hintdata/sft.yaml").read_bytes())["rules"]
    config = SweepConfig(
        prompt_version="m2-pilot-v1",
        level="L2",
        diagnosis_passes=2,
        max_tokens=256,
        primary_seed=1,
        replication_seed=2,
        replication_condition="c2",
        max_code_leak_rate=0,
        max_non_vietnamese_rate=0,
        language_and_code_rules=Rules.model_validate(raw_rules),
        conditions=[
            Condition(name="c1", include_failing_test=False, sampling=policy),
            Condition(name="c2", include_failing_test=True, sampling=policy),
            Condition(name="c3", include_failing_test=True, sampling=None),
        ],
    )
    units = list(schedule(models, config, [f"codeforces-{i}A" for i in range(40)]))
    assert len(set(units)) == 1440
    assert sum(row.seed == 2 for row in units) == 360
    assert all(row.condition == "c2" for row in units if row.seed == 2)
    results = JsonlResults(tmp_path)
    assert results.begin("{}") == set()
    first = Result(
        model_id=units[0].model_id,
        condition=units[0].condition,
        problem_id=units[0].problem_id,
        seed=units[0].seed,
        revision="a" * 40,
        serving_mode="vllm",
        prompt_version=config.prompt_version,
        generated_at="2026-11-25T00:00:00Z",
        status="ok",
        hint="hint",
        latency_seconds=1,
        completion_tokens=1,
        tokens_per_second=1,
        load_seconds=1,
        peak_vram_mib=1,
    )
    results.append(first)
    with results.path.open("ab") as stream:
        stream.write(b'{"partial":')
    assert results.begin("{}") == {first.key()}
    assert results.path.read_bytes().endswith(b"\n")
