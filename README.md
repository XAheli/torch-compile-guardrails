# torch-compile-guardrails

Activation scoring inside supported causal language models compiled with
`torch.compile`, with a reference gate that waits for the score covering a
token before release.

## Components

- `models/`: decoder adapters with an explicit activation tap and cached decode.
- `scoring/`: native PyTorch, opaque custom ops, Triton, and optional CUDA kernels.
- `serve/`: token coverage, calibrated policies, buffering, and text release.
- `integrations/vllm/`: experimental continuous-batching adapter and benchmarks.
- `experiments/study/`: data preparation, probe training, evaluation, and replay.
- `experiments/validation/`: numerical, calibration, repeatability, and client audits.
- `scripts/`: benchmarks, profiling, policy packaging, and the experiment runner.

All package directories are under `src/torch_compile_guardrails/`.

## Setup

Use Python 3.12 and a CUDA-enabled PyTorch/Triton installation. The recorded
GPU experiments used a custom PyTorch 2.14 build and Transformers 5.22.1.
The adapters depend on the pinned Transformers internals.

```bash
uv sync --extra dev --extra study --python 3.12
GUARDRAILS_PYTORCH_ROOT=/path/to/pytorch bash scripts/link_local_torch.sh
source scripts/activate_guardrails_env.sh
```

Torch and Triton are supplied separately. For an existing standard installation,
install this package into that environment with `pip install -e '.[dev,study]'`.
The optional CUDA extension also needs a compatible CUDA toolkit and C++ compiler.

## Train and serve

Install the optional HTTP dependencies with `pip install -e '.[serve]'` in an
environment with PyTorch. Supply separate JSONL files containing already-rendered
model inputs, for example `{"text":"...","label":0,"group_id":"example-1"}`.
Labels are `0` or `1`; use disjoint texts and group IDs across the two files.
The supported families are Qwen2, Qwen3, Llama and Mistral; call
`supported_model_families()` to list them. Other architectures and multimodal
inputs are not supported. A probe is tied to the model, revision, layer,
tokenizer and precision used for training.

```python
from torch_compile_guardrails import GuardedServer, train_probe

model = "Qwen/Qwen3-0.6B"
result = train_probe(model, "train.jsonl", "validation.jsonl", "probe.pt", layer=12)
GuardedServer(
    model=model,
    probe=result.checkpoint,
    layer=12,
    threshold=0.75,  # select and validate this for your data
    compile_decode=True,
    unsafe_allow_unverified=True,
).serve()
```

Send a streaming request:

```bash
curl -N http://127.0.0.1:8101/generate -H 'Content-Type: application/json' \
  -d '{"prompt":"Hello","max_new_tokens":16}'
```

The response contains JSON lines with `text` events and a final `end` or
`error` event. The reference server runs one request at a time. It checks the
score after consuming each candidate and before releasing its text. The server
requires `unsafe_allow_unverified=True` and does not accept calibrated policies.
A numeric threshold and whole-text labels do not establish calibration or
detector quality. For the separate Qwen3-only patched vLLM path, see
[vLLM integration](docs/VLLM_INTEGRATION.md).

Compiled decode normally sizes its cache for each request, which may trigger
recompilation. Set `static_cache_size` on `GuardedServer` to use a fixed cache
capacity; it must be at most `max_model_len` and fit each prompt plus output.
Larger caches use more memory, and sliding-window models may still recompile.

[`examples/train_and_serve.py`](examples/train_and_serve.py) provides a CLI for
the same workflow. Training uses the final token of each rendered text and
left-truncates long inputs; validate using an independent dataset before use.

## Other commands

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

This is a research prototype, with batch-one generation, a fixed lockstep
batch implementation, and an experimental vLLM adapter. Numerical agreement,
calibration transfer, classifier quality, and bytes withheld are separate
validation questions.
See [validation](docs/VALIDATION.md) and the
[serving integration contract](docs/VLLM_INTEGRATION.md).
