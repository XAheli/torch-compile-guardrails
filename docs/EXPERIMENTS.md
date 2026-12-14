# Experiments

Run from the repository root after installing `.[dev,study]` with a compatible
Torch environment. Model commands expect cached snapshots. Outputs belong in
`results/`; dataset access and checkpoints are not bundled.

## Probe pipeline

```bash
python -m torch_compile_guardrails.experiments.study.prepare_data \
  --out-dir results/data --revision DATASET_COMMIT
python -m torch_compile_guardrails.experiments.study.extract_features \
  --data-dir results/data --out-dir results/features --format chat
python -m torch_compile_guardrails.experiments.study.train_probes \
  --features results/features --out-dir results/probes --seeds 0 1 2
python -m torch_compile_guardrails.experiments.study.evaluate_probes \
  --features results/features --out-dir results/evaluation \
  --probe results/probes/probe-seed-0.pt
```

Preparation filters English text-only responses and separates prompt groups.
Record source revisions and audit overlap with prior training and evaluation.
The feature commands record model/layer settings. Training outputs remain
research artifacts until they satisfy the calibrated-policy contract.

## Additional commands

Use `python -m torch_compile_guardrails.experiments.study.NAME --help`.

| Commands | Purpose |
|---|---|
| `extract_prefixes`, `train_heads`, `temporal` | Prefix sampling and matched linear/MLP/temporal heads |
| `evaluate_heads`, `evaluate_external` | Response and prefix score evaluation |
| `localization`, `localization_external` | Evaluation against supplied onset annotations |
| `cached_replay`, `cached_heads`, `compiler_check`, `head_compile_check` | Fixed-input numerical and decision comparisons |
| `release_replay`, `chunk_replay`, `cascade` | Offline release policies on saved score trajectories |
| `calibration_shift`, `length_calibration`, `paired_analysis` | Operating-point and source diagnostics |
| `repeatability`, `live_policies` | Generated-output consistency and local policy timing |
| `export_mlp`, `validate_export`, `tokenizer_parity` | Export and adapter checks |

These commands consume the schemas produced by their corresponding feature
and score extractors. Historical replay results are exploratory evidence;
choosing a new threshold on inspected test data does not create a fresh test.

## Compiler and serving benchmarks

| Script | Measures |
|---|---|
| `bench_prefill_backends.py` | Prefill by scoring backend |
| `bench_decode_backends.py` | Cached decode and backend overhead |
| `bench_qwen_serving.py` | Equal-work decode and host observation |
| `bench_fixed_batch.py` | Fixed lockstep batch reference |
| `bench_release_policies.py` | Local callback latency with real generation |
| `bench_cuda_graph_decode.py` | Manual graph replay on supplied decode tokens |
| `capture_compile_evidence.py` | Captured graph and compiler evidence |
| `profile_release.py` | Profiler trace; not a latency benchmark |

Most benchmarks expose `--help` and an output path. Separate compilation,
warmup, prefill, decode, observation and text delivery. A score computed without
being read or enforced is a cost control, not an enforcement policy.

## Validation tools

Use `python -m torch_compile_guardrails.experiments.validation.NAME --help`.
These tools consume frozen selection manifests and per-request/per-token
records in the recorded study schemas.

| Commands | Purpose |
|---|---|
| `build_registry`, `collect_environment`, `collect_run_provenance` | Data grouping and run provenance |
| `replay_labeled`, `replay_wildguard_all`, `replay_8b` | Fixed-token numerical comparisons |
| `replay_calibration`, `compare_calibration_transfer`, `replay_logit` | Runtime thresholds and score-domain comparisons |
| `replay_repeatability`, `replay_fixed_determinism` | Generation and fixed-prefix repeatability |
| `latency_session`, `reference_http` | Local sink and loopback client delivery |
| `bench_sink`, `validate_sink_real` | Tokenizer chunk/stop-string behavior |
| `capture_singprobe_parity`, `align_singprobe_parity` | Released-head/engine-port parity; engine dependencies are separate |
| `audit_*`, `summarize_*` | Recount saved raw records and compare decisions |

Some validation selectors require the prior study input-directory layout,
passed explicitly through `--root` or a manifest. They do not download or
reconstruct missing historical inputs. Patched-engine experiments need the
corresponding engine build; they are not official baseline reproductions.

## Frozen runs

The runner snapshots source, verifies input hashes and requires a new output
directory. It records failures and detects mutation of the source snapshot.

```bash
python scripts/research_runner.py \
  --config examples/release_order.json --output results/release-order
```

For a new study, supply input paths/hashes and stages in a separate config.
Freeze checkpoints, thresholds, exclusions and primary endpoints before final
scoring. Report actual held-out interruption rates, client-visible exposure,
errors and paired uncertainty. Response labels alone do not locate unsafe text.
