# M2 baseline sweep

The generate phase consumes a locked JSONL dev set. Each line contains a
`problem` (`gx.baseline.types.Problem`) and `evidence`
(`gx.modules.m2_pilot.prompts.ProblemEvidence`). Its JSON manifest specifies the
ordered list of 40 `problem_ids` and the lowercase `sha256` of the input file.
Use the dev set approved in G2.4.

Lock the nine candidates, revisions, per-model c3 card source and thinking
controls in `configs/m2-sweep/candidates.yaml`. Lock the seed-2 condition, token
cap, and both X5 thresholds in `configs/m2-sweep/configs.yaml`. The validation
phase checks these files and the dev manifest without creating an output run
or invoking GPU tools.

The generator uses two pilot diagnosis calls with reproducible per-stage seeds.
The second diagnosis supplies the L2 generation prompt. The c1 generator
receives no failing-test evidence. Loading time runs from unit launch through
authenticated readiness. Per-item latency sums the model requests. VRAM is
sampled device-wide, so it includes existing GPU clients.

Invoke `python -m gx.m2_sweep validate` with `--dev`, `--dev-manifest`, and
`--output-dir`. After GPU handoff, use `generate` and pass `--serving-config`
with the bind address, vLLM binary, and service environment-file path. The
caller and service environment file must supply the same `VLLM_API_KEY`.
The model unit runs against an already-cached snapshot. `--smoke-model`
uses the first three problems and the three seed-1 conditions. Use a separate
output directory for the smoke and full sweep.

After generation, run `prepare-grading` with the same dev and sweep inputs.
This CPU phase produces the independent code-leak and Lingua rates and exports
LAK inputs for groups that pass both gates. The denominator is the count of
usable hints. The report records generated and usable counts together.
When the judge is approved, pass `judge_input.jsonl` to
`python -m gx.hintdata.judge` and select the judge via its YAML config.
`transport: openai` sends OpenAI-compatible structured output requests and
reads its Bearer token from `api_key_env`. For a provider exposing JSON mode,
set `api_response_format: json_object`.
