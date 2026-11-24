from pathlib import Path

from gx.m2_sweep.plan import Candidate, Candidates, Condition, Sampling, SweepConfig, schedule
from gx.m2_sweep.runner import JsonlResults, Result


def test_schedule_and_resume_keys(tmp_path: Path) -> None:
    policy = Sampling(temperature=0.2, top_p=1, top_k=-1, repetition_penalty=1)
    models = Candidates(
        candidates=[
            Candidate(
                id=f"test-{i}",
                enabled=i != 2,
                serving="bf16",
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
    config = SweepConfig(
        prompt_version="m2-pilot-v1",
        level="L2",
        diagnosis_passes=2,
        max_tokens=256,
        primary_seed=42,
        replication_seed=1234,
        smoke_max_tokens=1024,
        dev_manifest_sha256="a" * 64,
        conditions=[
            Condition(name="c1", include_failing_test=False, sampling=policy),
            Condition(name="c2", include_failing_test=True, sampling=policy),
            Condition(name="c3", include_failing_test=True, sampling=None),
        ],
    )
    units = list(schedule(models, config, [f"codeforces-{i}A" for i in range(40)]))
    assert len(set(units)) == 960
    assert all(row.seed == 42 for row in units)
    replicated = list(schedule(models, config, [f"codeforces-{i}A" for i in range(40)], "c2"))
    assert len(set(replicated)) == 320
    assert all(row.condition == "c2" and row.seed == 1234 for row in replicated)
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
        truncated_calls=0,
        total_calls=3,
    )
    results.append(first)
    with results.path.open("ab") as stream:
        stream.write(b'{"partial":')
    assert results.begin("{}") == {first.key()}
    assert results.path.read_bytes().endswith(b"\n")
