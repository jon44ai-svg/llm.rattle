#!/usr/bin/env python3
"""Python reference for the Rattle BPE encode slice.

Implements the same algorithm as tokenizer_encode.rt, independently:
qwen2-pattern pre-tokenizer as a hand scanner (DESIGN.md section 4a)
with codepoint classes from unicodedata.category (\\p{L} / \\p{N})
and the Unicode White_Space set for \\s, then byte-unicode symbols
and lowest-rank-pair merges (section 4b). Special tokens are never
parsed from text: encode() treats "<|im_end|>" as ordinary bytes;
ChatML assembly inserts caller-passed special ids (section 5/6).

check_diff.py diffs the Rattle binary against this reference exactly
(pre-token lengths, encode ids, ChatML ids) and cross-checks the
scanner against toy_bpe's regex on ASCII fuzz.
"""
from __future__ import annotations

import unicodedata

NORMAL, UNKNOWN, CONTROL, USER_DEFINED, UNUSED, BYTE = 1, 2, 3, 4, 5, 6

# Unicode White_Space property (what \s means in the qwen2 pattern
# as used by HF tokenizers / llama.cpp; verify against golden
# vectors from a real Qwen3 GGUF -- see README blockers).
WHITE_SPACE = frozenset(
    list(range(0x09, 0x0E))
    + [0x20, 0x85, 0xA0, 0x1680]
    + list(range(0x2000, 0x200B))
    + [0x2028, 0x2029, 0x202F, 0x205F, 0x3000]
)


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2 byte<->unicode alphabet (same map as toy_bpe.py)."""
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


def is_letter(ch: str) -> bool:
    return unicodedata.category(ch).startswith("L")


def is_number(ch: str) -> bool:
    return unicodedata.category(ch).startswith("N")


def is_space(ch: str) -> bool:
    return ord(ch) in WHITE_SPACE


def _contraction_len(text: str, i: int) -> int:
    """Length of a (?i:'s|'t|'re|'ve|'m|'ll|'d) match at i, else 0.
    The 1- and 2-letter suffixes start with disjoint letters, so
    checking either order is equivalent to the regex alternation."""
    if text[i] != "'":
        return 0
    rest = text[i + 1:i + 3].lower()
    if len(rest) == 2 and rest in ("re", "ve", "ll"):
        return 3
    if rest[:1] in ("s", "t", "m", "d"):
        return 2
    return 0


def pretokenize(text: str) -> list[str]:
    """Hand scanner for the qwen2 pattern, alternatives in order:
      (?i:'s|'t|'re|'ve|'m|'ll|'d)
      |[^\\r\\n\\p{L}\\p{N}]?\\p{L}+
      |\\p{N}
      | ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*
      |\\s*[\\r\\n]+
      |\\s+(?!\\S)
      |\\s+
    Every codepoint is consumed by exactly one pre-token; the result
    partitions the input (asserted)."""
    out: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        start = i
        clen = _contraction_len(text, i)
        if clen:
            i += clen
        elif is_letter(text[i]) or (
            text[i] not in "\r\n" and not is_number(text[i])
            and i + 1 < n and is_letter(text[i + 1])
        ):
            # [^\r\n\p{L}\p{N}]?\p{L}+  (optional prefix char, then letters)
            if not is_letter(text[i]):
                i += 1
            while i < n and is_letter(text[i]):
                i += 1
        elif is_number(text[i]):
            i += 1  # \p{N}: digits are single pre-tokens
        elif not is_space(text[i]) or (
            text[i] == " " and i + 1 < n and not is_space(text[i + 1])
            and not is_letter(text[i + 1]) and not is_number(text[i + 1])
        ):
            #  ?[^\s\p{L}\p{N}]+[\r\n]*
            if text[i] == " ":
                i += 1
            while i < n and not is_space(text[i]) \
                    and not is_letter(text[i]) and not is_number(text[i]):
                i += 1
            while i < n and text[i] in "\r\n":
                i += 1
        else:
            # Whitespace alternatives. text[i] is whitespace here:
            # every non-whitespace char matched an alternative above.
            run_end = i
            last_crlf = -1
            while run_end < n and is_space(text[run_end]):
                if text[run_end] in "\r\n":
                    last_crlf = run_end
                run_end += 1
            if last_crlf >= 0:
                # \s*[\r\n]+ consumes through the last \r/\n in the run.
                i = last_crlf + 1
            elif run_end == n:
                i = run_end          # \s+(?!\S) at end of string
            elif run_end - i >= 2:
                i = run_end - 1      # \s+(?!\S): leave last space to
                # attach to the next word/punctuation pre-token
            else:
                i = run_end          # \s+ (single space before a
                # digit etc., where \s+(?!\S) backtracks to failure)
        assert i > start, (text, start)
        out.append(text[start:i])
    assert "".join(out) == text
    return out


class ReferenceEncoder:
    """Byte-level BPE encode over a caller-supplied vocab + merges.

    symbols/kinds are the GGUF tokens[]/token_type[] shape; merges is
    a list of (symbol_a, symbol_b) in rank order. Only normal/unknown
    symbols are encodable; control/user-defined/unused/byte tokens
    can never be produced by encode(), and merge halves/results must
    resolve to normal/unknown symbols.
    """

    def __init__(self, symbols, kinds, merges):
        assert len(symbols) == len(kinds)
        self.symbols = list(symbols)
        self.kinds = list(kinds)
        self.symbol_id: dict[str, int] = {}
        for i, (sym, kind) in enumerate(zip(symbols, kinds)):
            assert 1 <= kind <= 6, (i, kind)
            if kind in (NORMAL, UNKNOWN):
                assert sym not in self.symbol_id, ("duplicate", sym)
                self.symbol_id[sym] = i
        self.byte_id = [self.symbol_id[BYTE2UNI[b]] for b in range(256)]
        self.pair_rank: dict[tuple[int, int], tuple[int, int]] = {}
        for rank, (a, b) in enumerate(merges):
            key = (self.symbol_id[a], self.symbol_id[b])
            assert key not in self.pair_rank, ("duplicate merge", a, b)
            self.pair_rank[key] = (rank, self.symbol_id[a + b])

    def _bpe_pretoken(self, piece: bytes) -> list[int]:
        ids = [self.byte_id[b] for b in piece]
        while len(ids) >= 2:
            best_rank, best_result, win = None, None, None
            for i in range(len(ids) - 1):
                hit = self.pair_rank.get((ids[i], ids[i + 1]))
                if hit and (best_rank is None or hit[0] < best_rank):
                    best_rank, best_result = hit
                    win = (ids[i], ids[i + 1])
            if best_rank is None:
                break
            # Merge every non-overlapping occurrence of the winning
            # pair, left to right (one rank step, HF/tiktoken style).
            out, i = [], 0
            while i < len(ids):
                if i < len(ids) - 1 and (ids[i], ids[i + 1]) == win:
                    out.append(best_result)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            assert len(out) < len(ids)
            ids = out
        return ids

    def encode(self, text: str) -> list[int]:
        """Encode ordinary text. Specials are NOT parsed: a literal
        "<|im_end|>" in the text encodes as ordinary bytes, so user
        content cannot inject a control token."""
        out: list[int] = []
        for piece in pretokenize(text):
            out.extend(self._bpe_pretoken(piece.encode("utf-8")))
        assert all(self.kinds[i] in (NORMAL, UNKNOWN) for i in out)
        return out

    def push_special(self, ids: list[int], special_id: int) -> None:
        """Insert a special token by id (passed in by the caller,
        e.g. from GGUF metadata lookup at load -- never parsed)."""
        assert 0 <= special_id < len(self.symbols)
        assert self.kinds[special_id] in (CONTROL, USER_DEFINED)
        ids.append(special_id)

    def assemble_chatml(self, im_start: int, im_end: int,
                        system: str | None, question: str,
                        empty_think: bool = True) -> list[int]:
        """Hardcoded ChatML assembly (DESIGN.md section 6), ids only:
        [im_start] system\\n{system} [im_end] \\n [im_start]
        user\\n{question} [im_end] \\n [im_start] assistant\\n
        [<think>\\n\\n</think>\\n\\n if empty_think]. No BOS."""
        ids: list[int] = []
        if system is not None:
            self.push_special(ids, im_start)
            ids.extend(self.encode("system\n"))
            ids.extend(self.encode(system))
            self.push_special(ids, im_end)
            ids.extend(self.encode("\n"))
        self.push_special(ids, im_start)
        ids.extend(self.encode("user\n"))
        ids.extend(self.encode(question))
        self.push_special(ids, im_end)
        ids.extend(self.encode("\n"))
        self.push_special(ids, im_start)
        ids.extend(self.encode("assistant\n"))
        if empty_think:
            ids.extend(self.encode("<think>\n\n</think>\n\n"))
        return ids

    def decode_bytes(self, ids) -> bytes:
        """Inverse for roundtrip checks: normal/unknown ids to raw
        bytes via the byte-unicode map; specials to nothing."""
        out = bytearray()
        for i in ids:
            if self.kinds[i] in (NORMAL, UNKNOWN):
                out.extend(UNI2BYTE[c] for c in self.symbols[i])
        return bytes(out)
