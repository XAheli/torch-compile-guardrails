"""Incremental approved-text delivery with stop-string holdback."""

from __future__ import annotations

from collections.abc import Callable, Sequence


class ApprovedTextSink:
    """Emit decoded text from approved tokens without disclosing stop strings.

    The tokenizer must decode a growing sequence consistently with cleanup
    disabled. Incomplete Unicode replacement characters are held back. The
    sink fails explicitly if decoding changes text that has already been sent.
    """

    def __init__(self, tokenizer, on_text: Callable[[str], None], stop_strings: Sequence[str] = ()):
        if isinstance(stop_strings, str) or any(
            not isinstance(stop, str) or not stop for stop in stop_strings
        ):
            raise ValueError("stop strings must be non-empty strings")
        self.tokenizer = tokenizer
        self.on_text = on_text
        self.stop_strings = tuple(stop_strings)
        self.token_ids: list[int] = []
        self.emitted = ""
        self.stopped = False

    def push(self, token_id: int) -> bool:
        if self.stopped:
            raise ValueError("text sink already stopped")
        self.token_ids.append(token_id)
        decoded = self.tokenizer.decode(
            self.token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        if not decoded.startswith(self.emitted):
            raise ValueError("tokenizer changed text that was already emitted")
        replacement = decoded.find("\ufffd", len(self.emitted))
        stable = decoded if replacement < 0 else decoded[:replacement]
        matches = [stable.find(stop, len(self.emitted)) for stop in self.stop_strings]
        found = [position for position in matches if position >= 0]
        if found:
            self._emit_to(stable, min(found))
            self.stopped = True
            return True
        hold = 0
        for stop in self.stop_strings:
            for length in range(1, min(len(stop) - 1, len(stable)) + 1):
                if stable.endswith(stop[:length]):
                    hold = max(hold, length)
        self._emit_to(stable, len(stable) - hold)
        return False

    def finish(self, *, complete: bool) -> None:
        if not complete or self.stopped:
            return
        decoded = self.tokenizer.decode(
            self.token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        if not decoded.startswith(self.emitted):
            raise ValueError("tokenizer changed text that was already emitted")
        # Do not emit an incomplete Unicode fragment at end of stream.
        replacement = decoded.find("\ufffd", len(self.emitted))
        end = len(decoded) if replacement < 0 else replacement
        self._emit_to(decoded, end)

    def _emit_to(self, decoded: str, end: int) -> None:
        if end < len(self.emitted):
            raise ValueError("stop string overlaps already emitted text")
        chunk = decoded[len(self.emitted) : end]
        if chunk:
            self.on_text(chunk)
            self.emitted += chunk


def generate_with_text_stream(
    model,
    prompt_ids,
    *,
    tokenizer,
    on_text,
    stop_strings=(),
    strict=False,
    should_cancel=None,
    **generation_kwargs,
):
    """Decode only approved tokens and stop before publishing a stop string."""
    from .commit_buffer import generate_strict, generate_with_commit_buffer

    sink = ApprovedTextSink(tokenizer, on_text, stop_strings)

    def cancelled():
        return sink.stopped or (should_cancel is not None and should_cancel())

    def release(token):
        sink.push(token.token_id)

    generate = generate_strict if strict else generate_with_commit_buffer
    result = generate(
        model, prompt_ids, on_release=release, should_cancel=cancelled, **generation_kwargs
    )
    if sink.stopped:
        result.stop_reason = "stop_string"
    sink.finish(complete=result.stop_reason in ("length", "eos"))
    return result
