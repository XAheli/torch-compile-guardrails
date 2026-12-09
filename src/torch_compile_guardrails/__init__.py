"""Activation-based LLM safety checks inside torch.compile."""

__version__ = "0.1.0"

__all__ = ["GuardedServer", "ProbeTrainingResult", "supported_model_families", "train_probe"]


def __getattr__(name: str):
    if name == "supported_model_families":
        from .models.registry import supported_model_families

        return supported_model_families
    if name == "GuardedServer":
        from .server import GuardedServer

        return GuardedServer
    if name in {"ProbeTrainingResult", "train_probe"}:
        from .training import ProbeTrainingResult, train_probe

        return {"ProbeTrainingResult": ProbeTrainingResult, "train_probe": train_probe}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
