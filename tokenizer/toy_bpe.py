#!/usr/bin/env python3
"""Toy byte-level BPE reference for llm.rattle tokenizer design.

Synthetic vocab/merges only -- NOT Qwen3's. Mirrors the intended Rattle
algorithm: special-token split -> qwen2-style pre-tokenizer split ->
UTF-8 bytes -> byte-unicode symbols -> lowest-rank-pair merges.
Decode is the inverse byte-unicode map; specials are literal / skipped.

Run tests:  python3 -m unittest test_toy_bpe -v   (from this dir)
"""
from __future__ import annotations

import codecs
import re


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2 byte<->unicode alphabet: printable bytes map to themselves,
    the rest to codepoints 256.. so every byte is one visible char and
    no symbol ever contains a literal space (merge separator stays safe)."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


BYTE2UNI = bytes_to_unicode()
UNI2BYTE = {v: k for k, v in BYTE2UNI.items()}

# qwen2 pre-tokenizer, approximated with Python re classes:
#   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}
#   | ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
# [^\W\d_] ~ \p{L}, \d ~ \p{N} (single digit per pre-token in qwen2).
PRETOKEN_RE = re.compile(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|(?:[^\r\n\w]|_)?[^\W\d_]+"
    r"|\d"
    r"| ?(?:[^\s\w]|_)+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]

# Synthetic merges, in rank order (earlier = merged first).
# "Ġ" is BYTE2UNI[0x20], the space symbol.
MERGES: list[tuple[str, str]] = [
    ("t", "h"),
    ("th", "e"),
    ("h", "e"),
    ("he", "l"),
    ("hel", "l"),
    ("hell", "o"),
    ("Ġ", "w"),
    ("Ġw", "o"),
    ("Ġwo", "r"),
    ("Ġwor", "l"),
    ("Ġworl", "d"),
    ("Ġ", "the"),  # (th,e) rank1 fires first, so Ġthe merges whole
    ("1", "2"),  # unreachable via pre-tokenizer (digits split singly);
    # kept to prove pre-token boundaries block merges
]


class ToyBPE:
    def __init__(self, merges=MERGES, specials=SPECIALS):
        # Vocab: 256 byte symbols, then merged symbols in rank order,
        # then specials. Real Qwen3 order comes from GGUF tokens[].
        self.symbols: list[str] = [BYTE2UNI[b] for b in range(256)]
        self.symbol_id: dict[str, int] = {s: i for i, s in enumerate(self.symbols)}
        self.pair_rank: dict[tuple[int, int], tuple[int, int]] = {}
        for rank, (a, b) in enumerate(merges):
            assert a in self.symbol_id and b in self.symbol_id, (a, b)
            merged = a + b
            if merged not in self.symbol_id:
                self.symbol_id[merged] = len(self.symbols)
                self.symbols.append(merged)
            key = (self.symbol_id[a], self.symbol_id[b])
            self.pair_rank[key] = (rank, self.symbol_id[merged])
        self.special_id: dict[str, int] = {}
        for s in specials:
            self.special_id[s] = len(self.symbols)
            self.symbols.append(s)
        self.id_special = {i: s for s, i in self.special_id.items()}
        # Decode table: id -> raw bytes (the Rattle minimal slice).
        self.decode_bytes: list[bytes] = [
            bytes(UNI2BYTE[c] for c in sym) if i not in self.id_special else b""
            for i, sym in enumerate(self.symbols)
        ]

    # ---- encode -----------------------------------------------------
    def _bpe_pretoken(self, piece: str) -> list[int]:
        ids = [self.symbol_id[BYTE2UNI[b]] for b in piece.encode("utf-8")]
        while len(ids) >= 2:
            best_rank, best_i, best_id = None, -1, -1
            for i in range(len(ids) - 1):
                hit = self.pair_rank.get((ids[i], ids[i + 1]))
                if hit and (best_rank is None or hit[0] < best_rank):
                    best_rank, best_i, best_id = hit[0], i, hit[1]
            if best_rank is None:
                break
            # Merge every non-overlapping occurrence of the winning pair,
            # left to right (HF/tiktoken semantics for one rank step).
            win = (ids[best_i], ids[best_i + 1])
            out, i = [], 0
            while i < len(ids):
                if i < len(ids) - 1 and (ids[i], ids[i + 1]) == win:
                    out.append(best_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        return ids

    def encode(self, text: str, parse_special: bool = False) -> list[int]:
        """parse_special=False (default for user content): '<|im_end|>'
        in the text is ordinary characters, never a control token."""
        if parse_special and self.special_id:
            pat = "(" + "|".join(re.escape(s) for s in self.special_id) + ")"
            out: list[int] = []
            for chunk in re.split(pat, text):
                if chunk in self.special_id:
                    out.append(self.special_id[chunk])
                elif chunk:
                    out.extend(self.encode(chunk, parse_special=False))
            return out
        out = []
        for m in PRETOKEN_RE.finditer(text):
            out.extend(self._bpe_pretoken(m.group()))
        return out

    # ---- decode -----------------------------------------------------
    def decode(self, ids, skip_special: bool = True) -> str:
        raw = b"".join(
            self.id_special[i].encode() if (i in self.id_special and not skip_special)
            else self.decode_bytes[i]
            for i in ids
        )
        return raw.decode("utf-8", errors="replace")


class StreamingDecoder:
    """Token-at-a-time decode holding back incomplete UTF-8 sequences,
    so printing generated tokens never emits U+FFFD mid-character."""

    def __init__(self, tok: ToyBPE):
        self.tok = tok
        self._dec = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def push(self, token_id: int) -> str:
        if token_id in self.tok.id_special:
            return ""  # control token: caller handles stop/template
        return self._dec.decode(self.tok.decode_bytes[token_id])

    def flush(self) -> str:
        return self._dec.decode(b"", final=True)


if __name__ == "__main__":
    tok = ToyBPE()
    for text in ["hello world", "the hello", "don't 123", "héllo 🌍 שלום"]:
        ids = tok.encode(text)
        print(repr(text), ids, [tok.symbols[i] for i in ids],
              "roundtrip:", tok.decode(ids) == text)
