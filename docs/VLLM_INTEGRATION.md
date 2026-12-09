# Experimental vLLM integration

The adapter uses vLLM 0.34.0, Qwen3, one GPU, and a trained FP32 MLP head.
It returns scores through a patched engine and holds each generated token
until its consumed-token score arrives. This is a research integration.

Create a separate vLLM environment and an overlay; the installed wheel remains
unchanged. Use the pinned model snapshot and checkpoint from your experiment.

```bash
uv venv --python 3.12 /tmp/vllm-env
uv pip install --python /tmp/vllm-env/bin/python 'vllm==0.34.0'
/tmp/vllm-env/bin/python scripts/create_vllm_overlay.py --output /tmp/vllm-guardrails
export PYTHONPATH=/tmp/vllm-guardrails:$PWD/src
export GUARDRAILS_VLLM=1 GUARDRAILS_OBSERVE=1 GUARDRAILS_SCORE_LAYER=20
export GUARDRAILS_PROBE_PATH=/path/to/probe.pt
export GUARDRAILS_PROBE_SHA256=CHECKPOINT_SHA256
export GUARDRAILS_MODEL_ID=Qwen/Qwen3-8B GUARDRAILS_MODEL_REVISION=MODEL_COMMIT
/tmp/vllm-env/bin/python -m torch_compile_guardrails.integrations.vllm.server \
  --model /path/to/model/snapshot --mode strict
```

`/generate` accepts `prompt_token_ids`, `max_tokens`, `buffer_tokens`, and
`natural_eos`; it streams JSON lines. `strict` applies the server's
`--policy-threshold`. Client threshold changes and audit output require
`--enable-test-controls`. All-allow requests require `--allow-all-override`;
they validate score transport without enforcing the safety policy.

The server requests one extra token to obtain the final candidate's score.
It applies EOS and stop strings after approval and discards an unscored tail.
Scores carry consumed token IDs and absolute positions; mismatches fail closed.
Test injection and forced tokens require `--enable-test-controls`.
For fast ByteLevel tokenizers, the text sink distinguishes literal replacement
characters from incomplete UTF-8; other tokenizers use conservative holdback.

The `immediate`, `consume`, `compute`, and `observe` modes isolate serving
costs. Set `GUARDRAILS_VLLM=0` for `immediate` and `consume`; use `1` for the
other modes. Set `GUARDRAILS_OBSERVE=0` for `compute` and `1` for `observe`
and `strict`. `synthetic-linear` as the probe path selects an untrained linear
head; `GUARDRAILS_HEAD_BACKEND` chooses `native`, `custom_op`, `triton_op`,
`external_cuda`, or `strided_cuda`. CUDA extensions build before graph capture.
The trained MLP uses the native backend and requires its model ID, revision,
layer, and checkpoint hash to be specified.
Set `GUARDRAILS_HEAD_EXECUTION=eager` to run the head outside the compiled model.
`GUARDRAILS_PACKED_COPY=1` and `GUARDRAILS_SELECT_ROWS=1` enable experimental
transfer and row-selection variants; validate them for each deployment.

This adapter does not support distributed serving, microbatching, LoRA, or
speculative decoding. Its score stream requires cumulative output. Prefix caching,
preemption, disconnects, and tokenizer behavior require validation for the
specific deployment. The stock vLLM API server does not apply this release gate.

See `scripts/build_vllm_workload.py`, `scripts/audit_vllm_stream.py`,
`scripts/audit_vllm_faults.py`, `scripts/replay_vllm_hf_scores.py`,
`scripts/bench_vllm_stream.py`, and `scripts/recount_vllm_run.py` for the
evaluation tools. The load client requires `aiohttp`. Keep checkpoints, request
logs, compiler traces, and benchmark results outside the repository.
`scripts/summarize_vllm_trace_fusion.py` extracts kernel source mappings from
a `TORCH_TRACE` log; generated mappings alone do not show runtime execution.
`scripts/run_vllm_backpressure_server.py` and `scripts/audit_vllm_backpressure.py`
provide a constrained-buffer transport test; they are not performance settings.
Pass `--warmup-check-script` to the campaign runner to require completed
warmup requests covering the workload's prompt groups and output limits.
The runner passes the workload to its audit; `--audit-prompt-lengths` selects
specific prefix lengths.
The server and load driver raise their file-descriptor soft limits to at least
8,192 by default; both expose command-line controls for that limit.
`scripts/bootstrap_vllm_latency.py` compares matched sessions using paired time
blocks; inspect errors and backlog separately when interpreting its intervals.
`examples/vllm_production_h100.json` records the H100 study configuration;
the model, checkpoint, and workload are separate artifacts.

For a copied campaign with five sessions at each rate:

```bash
python scripts/analyze_vllm_campaign.py /path/to/campaign \
  --candidate patch --candidate strict --expected-sessions 5 \
  --expected-rates 1 4 6 8 10 12 --slo-sensitivity --resources --require-idle-at-start \
  --block-seconds 60 --capacity --output /path/to/analysis
```

Set `--server-clock-offset-seconds` from a clock check between pods. The SLO
budgets and backlog limit are examples, not deployment requirements.
