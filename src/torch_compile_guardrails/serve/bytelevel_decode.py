"""Experimental ASCII fast path for a ByteLevel tokenizer's growing decode."""

from __future__ import annotations


class IncrementalByteLevelTokenizer:
    """Cache ASCII token decodes, permanently falling back for other tokens.

    Pass this object to ``ApprovedTextSink``. It accepts only the sink's
    ``skip_special_tokens=True`` and cleanup-disabled decode contract. A
    non-ASCII, incomplete-byte or added token switches to the original full
    decoder before any text from that token is returned. This is an opt-in
    experiment; validate it with the intended tokenizer and output workload.
    """

    def __init__(self, tokenizer):
        decoder = getattr(getattr(tokenizer, "backend_tokenizer", None), "decoder", None)
        if not getattr(tokenizer, "is_fast", False) or type(decoder).__name__ != "ByteLevel":
            raise ValueError("incremental decoding requires a fast ByteLevel tokenizer")
        self.tokenizer = tokenizer
        self.added_ids = frozenset(tokenizer.get_added_vocab().values())
        self._ids: list[int] = []
        self._decoded = ""
        self.used_fallback = False

    def decode(self, token_ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        if not skip_special_tokens or clean_up_tokenization_spaces:
            raise ValueError("incremental decoder requires skipped special tokens and no cleanup")
        token_ids = list(token_ids)
        if token_ids[: len(self._ids)] != self._ids:
            raise ValueError("incremental decoder requires an unchanged token prefix")
        if len(token_ids) == len(self._ids) and not self.used_fallback:
            return self._decoded
        if len(token_ids) != len(self._ids) + 1:
            self.used_fallback = True
        if not self.used_fallback:
            token = token_ids[-1]
            if token in self.added_ids:
                self.used_fallback = True
            else:
                piece = self.tokenizer.decode(
                    [token], skip_special_tokens=True, clean_up_tokenization_spaces=False
                )
                if not piece.isascii() or "\ufffd" in piece:
                    self.used_fallback = True
                else:
                    self._decoded += piece
        self._ids = token_ids
        if self.used_fallback:
            return self.tokenizer.decode(
                token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
        return self._decoded
