# M2 sweep runbook

See [M2 sweep decisions](../../docs/M2_SWEEP.md) for the locked protocol and
sampling provenance. Use the A6000 dev-select JSONL and its original manifest
with all commands. The runner verifies both hashes.

- Run `python -m gx.m2_sweep validate --dev "$DEV" --dev-manifest "$MANIFEST" --output-dir "$OUT"`.
- After GPU handoff, use `generate` with the same arguments plus
  `--serving-config configs/m2-sweep/serving-a6000.yaml` and
  `--smoke-model Qwen/Qwen3.5-4B`. Run `measure` with the same smoke model
  to report loading, generation, sampled device peak, and truncation. Before
  the official run, lock `max_tokens` in YAML from the smoke decision.
- Use a separate output for the official seed-42 generation, with no
  `--smoke-model`. Run `prepare-grading` after generation. It applies X5 and
  exports `judge_input.jsonl` for the approved LAK judge.
- Run `python -m gx.hintdata.judge --config "$JUDGE_CONFIG" --input "$OUT/judge_input.jsonl" --output-dir "$JUDGE_OUT"`.
- For seed 1234, use a separate output and pass `--seed1-dir "$OUT"`
  and `--seed1-verdicts "$JUDGE_OUT/judge_verdicts.jsonl"` for generation
  and grading preparation. The runner identifies the winning condition from
  completed seed-42 verdicts. After both runs are judged, use `rank`
  with those same arguments and `--verdicts` for seed 1234.
- Calibration requires the 40 human labels with the same item IDs as all four
  judge runs. Store outputs as `20b-low.jsonl`, `20b-medium.jsonl`,
  `120b-low.jsonl`, and `120b-medium.jsonl` under the comparison directory.
  Run `python -m gx.hintdata.judge.calibrate --labels "$LABELS" --runs "$COMPARISON"`.
  Pass `--usage-cost` with measured provider billing and an
  `estimated_sweep_usd` for each cloud configuration to evaluate the cost gate.
  For the selected repeat, add the matching `*-repeat.jsonl` and recompute.

The transient server uses the vLLM binary and environment file in YAML.
The caller and the environment file supply the same `VLLM_API_KEY`. Set the
environment file to user-only permissions and point its `HF_HUB_CACHE` to
the approved snapshots. Serving stays offline. Check the FP8 Marlin kernel
in startup logs on A6000. Cleanly shut down each model before the next load.

Serving the local judge requires its approved dedicated HF cache via
`GX_JUDGE_HUB_CACHE` and the separate GPU handoff. Launch
`scripts/hintdata/serve-lak-judge.sh serve configs/hint/judge-lak.yaml` in a
dedicated user unit. It binds to port 8002 so the sweep server can stay on
port 8001 during coexistence measurements. Use journal startup reports to verify TRITON_ATTN and
MXFP4 Marlin. The cloud adapter uses `OLLAMA_API_KEY`.

### Host recovery and pending candidates

A failed model records its stage and journal tail in `generation_failures.json`.
Rows already committed remain keyed by model, condition, problem and seed.
The runner finishes visiting the other models before retrying a failed model
once. A foreign GPU process pauses the entire launch after at most 600 seconds.
The process is left running.

Sailor2 serves at ctx 4096 and tokenizes the actual request before generation.
Its completion limit is the smaller of the locked cap and the context
remainder after a 16-token reserve. A remainder below 256 is recorded as
`context_overflow` and counts toward the X5 invalid rate. SEA-LION remains in
the registry. An unavailable snapshot or inability to fit is a serving failure.

When machine verdicts are available, join them by `item_id` into the judge
input as `machine_verdict`. Pass only the verdict label from the machine map.
Both judge transports then receive the same evidence.

The top-1 training smoke overlay locks microbatch 1, gradient checkpointing
and an OOM-only NF4 fallback. Resolve the remaining GPU hours as the F13
budget before smoke. The existing training adapter is pinned to Gemma-4-12B.
Any other winner requires its compatible, revision-pinned adapter and the
SFT inputs with the 40 dev problems excluded before launch.
