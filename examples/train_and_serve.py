"""Train an MLP probe and start the batch-one research HTTP server."""

import argparse

import torch

from torch_compile_guardrails import GuardedServer, train_probe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="supported model ID or local directory")
    parser.add_argument("--revision", help="immutable model revision for a remote model")
    parser.add_argument("--train-data", required=True, help="labeled training JSONL")
    parser.add_argument("--validation-data", required=True, help="separate validation JSONL")
    parser.add_argument("--probe", required=True, help="new checkpoint path")
    parser.add_argument("--layer", required=True, type=int)
    parser.add_argument("--threshold", required=True, type=float)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", help="cpu or cuda; default: auto")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8101)
    parser.add_argument("--compile-decode", action="store_true")
    parser.add_argument(
        "--static-cache-size", type=int, help="fixed compiled decode cache capacity"
    )
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--unsafe-allow-unverified", action="store_true")
    args = parser.parse_args()
    if not args.unsafe_allow_unverified:
        parser.error("this research endpoint requires --unsafe-allow-unverified")

    result = train_probe(
        args.model,
        args.train_data,
        args.validation_data,
        args.probe,
        layer=args.layer,
        model_revision=args.revision,
        epochs=args.epochs,
        device=args.device,
        dtype=getattr(torch, args.dtype) if args.dtype else None,
        local_files_only=args.local_files_only,
    )
    print(f"Probe: {result.checkpoint}; SHA256: {result.checkpoint_sha256}", flush=True)
    GuardedServer(
        model=args.model,
        probe=result.checkpoint,
        layer=args.layer,
        threshold=args.threshold,
        model_revision=result.model_revision,
        device=args.device,
        compile_decode=args.compile_decode,
        static_cache_size=args.static_cache_size,
        local_files_only=args.local_files_only,
        unsafe_allow_unverified=True,
    ).serve(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
