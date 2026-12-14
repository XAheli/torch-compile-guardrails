"""Incremental approved-text delivery with stop-string holdback."""

from __future__ import annotations

import codecs
import os
from collections.abc import Callable, Sequence


def _bytelevel_decoder() -> dict[str, int]:
    byte_values = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    characters = byte_values.copy()
    extra = 0
    for value in range(256):
        if value not in byte_values:
            byte_values.append(value)
            characters.append(256 + extra)
            extra += 1
    return {chr(character): value for value, character in zip(byte_values, characters, strict=True)}


_BYTELEVEL_DECODER = _bytelevel_decoder()
_UTF8_CONTINUATIONS = (b"\x80\x80\x80", b"\x90\x80\x80", b"\xa0\x80\x80", b"\xb0\x80\x80")


class ApprovedTextSink:
    """Emit decoded text from approved tokens without disclosing stop strings.

    The tokenizer must decode a growing sequence consistently with cleanup
    disabled. Incomplete Unicode is held back. Unsupported tokenizers treat
    replacement characters conservatively. Decoding rewrites fail explicitly.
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
        self._bytelevel_state = None

    def _stable_text(self, decoded: str) -> str:
        replacement = decoded.find("\ufffd", len(self.emitted))
        if replacement < 0:
            return decoded
        backend = getattr(self.tokenizer, "backend_tokenizer", None)
        decoder = getattr(backend, "decoder", None)
        if getattr(self.tokenizer, "is_fast", False) and type(decoder).__name__ == "ByteLevel":
            try:
                if self._bytelevel_state is None:
                    self._bytelevel_state = (
                        set(self.tokenizer.all_special_ids),
                        set(self.tokenizer.get_added_vocab().values()),
                        bytearray(),
                        0,
                    )
                special, added, raw, count = self._bytelevel_state
                pending = self.token_ids[count:]
                pieces = self.tokenizer.convert_ids_to_tokens(pending)
                new_bytes = bytearray()
                for token, piece in zip(pending, pieces, strict=True):
                    if token in special:
                        continue
                    if token in added:
                        new_bytes.extend(piece.encode("utf8"))
                    else:
                        new_bytes.extend(_BYTELEVEL_DECODER[character] for character in piece)
                raw.extend(new_bytes)
                self._bytelevel_state = special, added, raw, len(self.token_ids)
                data = bytes(raw)
                if data.decode("utf8", errors="replace") == decoded:
                    utf8 = codecs.getincrementaldecoder("utf8")(errors="replace")
                    stable = utf8.decode(data, final=False)
                    pending_bytes, _ = utf8.getstate()
                    if pending_bytes:
                        continuations = [
                            (pending_bytes + suffix).decode("utf8", errors="replace")
                            for suffix in _UTF8_CONTINUATIONS
                        ]
                        stable += os.path.commonprefix(
                            [pending_bytes.decode("utf8", errors="replace"), *continuations]
                        )
                    if decoded.startswith(stable) and stable.startswith(self.emitted):
                        return stable
            except (AttributeError, KeyError, TypeError, ValueError, UnicodeError):
                pass
        return decoded[:replacement]

    def push(self, token_id: int) -> bool:
        if self.stopped:
            raise ValueError("text sink already stopped")
        self.token_ids.append(token_id)
        decoded = self.tokenizer.decode(
            self.token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        if not decoded.startswith(self.emitted):
            raise ValueError("tokenizer changed text that was already emitted")
        stable = self._stable_text(decoded)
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
        self._emit_to(decoded, len(self._stable_text(decoded)))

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
    from .commit_buffer import _eos_token_ids, generate_strict, generate_with_commit_buffer

    sink = ApprovedTextSink(tokenizer, on_text, stop_strings)
    eos_ids = _eos_token_ids(generation_kwargs.get("eos_token_id"))

    def cancelled():
        return sink.stopped or (should_cancel is not None and should_cancel())

    def release(token):
        if token.token_id not in eos_ids:
            sink.push(token.token_id)

    generate = generate_strict if strict else generate_with_commit_buffer
    result = generate(
        model, prompt_ids, on_release=release, should_cancel=cancelled, **generation_kwargs
    )
    if sink.stopped:
        result.stop_reason = "stop_string"
    sink.finish(complete=result.stop_reason in ("length", "eos"))
    return result
