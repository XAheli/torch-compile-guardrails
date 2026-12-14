# Probe and calibration contract

The reference generators require a `CalibratedPolicy` unless research code opts
into `unsafe_allow_unverified=True`. The batch-one `GuardedServer` only supports
the unverified path; it does not accept a calibrated policy. Raw gates and
coordinators do not validate the detector's training or labels.

## Probe

Version 2 metadata binds weights to model/tokenizer revisions, chat template,
thinking setting, layer/tap, normalization, label semantics, score dtype/domain
and the training-manifest hash. Revisions are immutable commits. Parameters
must have the declared shapes and finite values. Version 1 remains readable
but cannot satisfy calibrated execution.

## Policy and manifests

The policy JSON contains:

- `schema_version: 1`, `status: "calibrated_for_execution"`.
- `probe_sha256`, `training_manifest_sha256`, `calibration_manifest_sha256`.
- Exact binary64 `threshold_hex` and derived `fp32_cutoff_hex`.
- `comparator: ">="`, `score_dtype: "float32"`, `score_domain: "sigmoid_probability"`.
- `execution`: the runtime fingerprint plus tokenizer identity/template fields.

The training manifest has `schema_version: 1`, `kind: "probe_training"`,
`model_id`, `model_revision`, `score_layer`, `dataset`, `training_groups`,
`training_data_sha256` and `training_code_sha256`.

The calibration manifest has `schema_version: 1`,
`kind: "threshold_calibration"`, `probe_sha256`, `execution`, `threshold_hex`,
`source`, `source_revision`, `calibration_groups`, `score_trace_sha256`,
`target_false_interruption_rate` and `method`.

The execution fingerprint covers model/layer, dtype, scorer, cache/capacity,
batch size, compiled-decode settings, compiler configuration, software/device
identity and numerical settings. Obtain it from `runtime_identity`; do not
invent fields to fit an existing policy. Tokenizer identity must be supplied
because token tensors do not establish their preprocessing.

Package completed training and calibration artifacts:

```bash
python scripts/create_calibrated_policy.py \
  --probe /path/probe.pt --training-manifest /path/training.json \
  --calibration-manifest /path/calibration.json --output /path/policy.json
```

The loader checks hashes and agreement between manifests. The generator checks
the live runtime, probe parameters and text identity before prefill or release.
The FP32 cutoff preserves the host threshold's `>=` decision for valid FP32
scores; invalid scores block.

These checks establish artifact consistency, not label quality, independent
evaluation, calibration transfer, arbitrary callable behavior or semantic safety.
