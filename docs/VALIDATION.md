# Validation

## Reference contracts

- A released token has a passing score covering that token in the same request
  and epoch. Prefill alone does not screen the first sampled token.
- Unsupported or nonempty initial caches fail before generation. Reset/reuse
  checks depend on the supported cache implementation.
- Calibrated execution binds the live probe/runtime to its manifests.
- Host/device threshold comparisons share an exact FP32 decision boundary;
  invalid scores fail closed.
- Text sinks preserve checked token coverage across buffering and stop strings.

Tests cover finite cache, lifecycle, boundary, tokenizer, artifact and reporting
fixtures. CUDA/operator/model checks require their declared environment.

## Limits

Compiled and eager model scores or next-token predictions need not be identical.
Shared-feature head checks do not establish full-model numerical equivalence.
Runtime-specific calibration can change thresholds without solving source shift.

The experimental SingProbe port failed a prior finite parity fixture. Treat
adapter comparisons as provisional until their exact configuration is qualified.
Repeated generation also showed selected output discrepancies. Packed transfer
and the ASCII sink remain opt-in experiments.

Existing response labels support response classification. Unsafe-sentence or
span labels support their stated localization outcomes. Neither labels new
generated text automatically. Synthetic score overrides test release ordering,
not detector quality.

## Study requirements

1. Freeze source, environment, inputs, labels and all prior data uses.
2. Qualify numerical behavior and faithful baselines on development fixtures.
3. Separate train/development/calibration/test by prompt and related families.
4. Freeze thresholds and policies before held-out evaluation.
5. Measure delivered annotated content, benign interruption and actual client
   latency together; retain never-triggered, no-text and error outcomes.
6. Use paired group-level uncertainty and pilot-derived sample sizes.
7. Reproduce central results from a fresh environment.

Continuous batching, speculative decoding and production engine lifecycle
behavior require separate validation. See [experiment commands](EXPERIMENTS.md).
