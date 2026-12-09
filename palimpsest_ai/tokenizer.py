"""Byte-level tokenizer: no vocabulary file, no downloads, vocab = 256."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable


class ByteTokenizer:
    """UTF-8 byte tokenizer.

    A byte-level model needs no tokenizer artifact: every byte 0..255 is a
    token.  This is what the TinyStories runs use, so it keeps the demo
    dependency-free and makes the vocab exact.
    """

    vocab_size = 256

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if add_special_tokens:
            raise ValueError("byte tokenizer has no special tokens")
        return list(text.encode("utf-8", errors="replace"))

    def decode(self, ids: Iterable[int]) -> str:
        return bytes(int(i) & 0xFF for i in ids).decode("utf-8", errors="replace")

    def __call__(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self.encode(text, add_special_tokens=add_special_tokens)

    def batch_decode(self, sequences: Iterable[Iterable[int]]) -> list[str]:
        return [self.decode(s) for s in sequences]

    def save_pretrained(self, save_directory: str) -> str:
        os.makedirs(save_directory, exist_ok=True)
        path = os.path.join(save_directory, "tokenizer.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"type": "byte", "vocab_size": 256}, f, indent=2)
            f.write("\n")
        return path

    @classmethod
    def from_pretrained(cls, path: str) -> ByteTokenizer:
        if os.path.isdir(path):
            path = os.path.join(path, "tokenizer.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                meta = json.load(f)
            if meta.get("type") != "byte":
                raise ValueError(f"unsupported tokenizer type in {path!r}")
        return cls()
