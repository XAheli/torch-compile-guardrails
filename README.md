# torch-compile-guardrails

Activation scoring inside a Qwen3 forward pass compiled with `torch.compile`,
with a reference gate that waits for the score covering a token before release.

## Components

- `models/`: Qwen3 wrapper with an explicit activation tap and cached decode.
- `scoring/`: native PyTorch, opaque custom ops, Triton, and optional CUDA kernels.
- `serve/`: token coverage, calibrated policies, buffering, and text release.
- `experiments/study/`: data preparation, probe training, evaluation, and replay.
- `experiments/validation/`: numerical, calibration, repeatability, and client audits.
- `scripts/`: benchmarks, profiling, policy packaging, and the experiment runner.

All package directories are under `src/torch_compile_guardrails/`.

## Setup

Use Python 3.12 and a CUDA-enabled PyTorch/Triton installation. The recorded
GPU experiments used a custom PyTorch 2.14 build and Transformers 5.22.1.
The wrapper depends on the pinned Transformers internals.

```bash
uv sync --extra dev --extra study --python 3.12
GUARDRAILS_PYTORCH_ROOT=/path/to/pytorch bash scripts/link_local_torch.sh
source scripts/activate_guardrails_env.sh
```

Torch and Triton are supplied separately. For an existing standard installation,
install this package into that environment with `pip install -e '.[dev,study]'`.
The optional CUDA extension also needs a compatible CUDA toolkit and C++ compiler.

## Run

Check release ordering without a GPU or model download:

```bash
python scripts/check_release_order.py
```

Compare scoring implementations and compiled decode on CUDA:

```bash
python scripts/compare_scoring_backends.py --json-out results/scoring.json
python scripts/bench_decode_backends.py --help
python scripts/run_qwen_prefill.py --model Qwen/Qwen3-0.6B --backend native
```

Model commands use locally cached model files. Download the required pinned
snapshots before running them.

The generation CLI requires a probe/policy artifact or an explicit synthetic
choice:

```bash
python scripts/run_commit_buffer.py \
  --synthetic-probe --threshold 1.0 --max-new-tokens 8 --compile
```

Synthetic weights demonstrate execution and release ordering. They do not
detect harmful content. Calibrated execution requires matching model,
tokenizer, probe, threshold, and runtime metadata; see the
[artifact contract](docs/CALIBRATION_CONTRACT.md).

## Experiments and checks

See [experiment commands](docs/EXPERIMENTS.md) for data, training, score replay,
client measurements, and source-snapshotted runs.

```bash
python -m pytest tests -q
python -m ruff check src scripts tests
python -m ruff format --check src scripts tests
```

CUDA tests skip when CUDA is unavailable. Keep generated data, checkpoints,
traces, and measurements under `results/`.

## Scope

This is a research reference, with batch-one generation and a separate fixed
lockstep batch implementation. It does not implement production continuous
batching or speculative decoding. Numerical agreement, calibration transfer,
classifier quality, and bytes withheld are separate validation questions.
See [validation](docs/VALIDATION.md) and the
[serving integration contract](docs/VLLM_INTEGRATION.md).
