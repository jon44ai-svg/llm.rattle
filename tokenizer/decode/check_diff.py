#!/usr/bin/env python3
"""Diff tokenizer_decode (Rattle) against the Python reference.

Synthetic vocab comes from ../tokenizer/toy_bpe.py (256 byte symbols,
merged symbols, 3 control specials) plus extras the toy does not
have: user-defined / unused / unknown / byte tokens and normal
tokens whose raw bytes are invalid or incomplete UTF-8. The vocab
is written as "<token_type>\\t<symbol>" lines, token ids as a
whitespace-separated file; the Rattle binary prints a canonical
summary (blob offsets + per-token hex, per-step streaming emit +
holdback size, flush, total) that is diffed exactly against the
reference computed here from toy_bpe's UNI2BYTE map.

Streaming reference: maximal-subpart U+FFFD replacement, cross-
checked against codecs' incremental UTF-8 decoder (errors="replace")
on the same byte stream, so the reference itself is pinned to the
stdlib behaviour the Rattle code claims to match.

Also checks rejection parity: invalid symbol codepoint, malformed
byte token, out-of-range token_type, malformed vocab/ids files all
exit 1 with "error: ..."; an empty vocab streams nothing.

Run: python3 check_diff.py   (exit 0 = pass)   Build first: ./build.sh
"""
import codecs
import difflib
import os
import random
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "tokenizer"))
from toy_bpe import BYTE2UNI, UNI2BYTE, ToyBPE  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(HERE, "tokenizer_decode")

NORMAL, UNKNOWN, CONTROL, USER_DEFINED, UNUSED, BYTE = 1, 2, 3, 4, 5, 6
SKIPPED = {CONTROL, USER_DEFINED, UNUSED}
REPLACEMENT = "�".encode("utf-8")


def build_vocab():
    """[(token_type, symbol)] -- ids are list indices."""
    tok = ToyBPE()
    vocab = []
    for sym in tok.symbols:
        kind = CONTROL if sym in tok.special_id else NORMAL
        vocab.append((kind, sym))
    # Extras beyond the toy vocab.
    vocab.append((USER_DEFINED, "<|user_defined|>"))
    vocab.append((UNUSED, "<unused_0>"))
    vocab.append((UNKNOWN, "<unk>"))
    vocab.append((BYTE, "<0x41>"))   # 'A'
    vocab.append((BYTE, "<0x00>"))   # NUL byte
    vocab.append((BYTE, "<0xff>"))   # lowercase hex, invalid UTF-8 byte
    # Normal tokens carrying raw bytes that are not valid UTF-8 alone.
    for raw in (b"\xe2\x82",        # incomplete euro sign
                b"\xff\xfe",        # invalid leads
                b"\xed\xa0\x80",    # surrogate encoding
                b"\xc0\xaf"):       # overlong '/'
        vocab.append((NORMAL, "".join(BYTE2UNI[b] for b in raw)))
    return tok, vocab


def reference_decode_bytes(vocab):
    out = []
    for kind, sym in vocab:
        if kind in SKIPPED:
            out.append(b"")
        elif kind == BYTE:
            out.append(bytes([int(sym[3:5], 16)]))
        else:
            out.append(bytes(UNI2BYTE[c] for c in sym))
    return out


# --- streaming reference: maximal-subpart replacement ---------------

def utf8_step(b):
    """(kind, n): kind in valid/incomplete/invalid; n = bytes consumed
    (for invalid, the maximal subpart). Mirrors tokenizer_decode.rt."""
    lead = b[0]
    if lead < 0x80:
        return ("valid", 1)
    if 0xC2 <= lead <= 0xDF:
        need, lo, hi = 2, 0x80, 0xBF
    elif lead == 0xE0:
        need, lo, hi = 3, 0xA0, 0xBF
    elif 0xE1 <= lead <= 0xEC:
        need, lo, hi = 3, 0x80, 0xBF
    elif lead == 0xED:
        need, lo, hi = 3, 0x80, 0x9F
    elif 0xEE <= lead <= 0xEF:
        need, lo, hi = 3, 0x80, 0xBF
    elif lead == 0xF0:
        need, lo, hi = 4, 0x90, 0xBF
    elif 0xF1 <= lead <= 0xF3:
        need, lo, hi = 4, 0x80, 0xBF
    elif lead == 0xF4:
        need, lo, hi = 4, 0x80, 0x8F
    else:
        return ("invalid", 1)
    for j in range(1, need):
        if j >= len(b):
            return ("incomplete", j)
        jlo, jhi = (lo, hi) if j == 1 else (0x80, 0xBF)
        if not jlo <= b[j] <= jhi:
            return ("invalid", j)
    return ("valid", need)


class RefStream:
    def __init__(self, vocab, decode_bytes):
        self.vocab = vocab
        self.decode_bytes = decode_bytes
        self.pending = b""

    def _drain(self, final):
        out, i, buf = bytearray(), 0, self.pending
        while i < len(buf):
            kind, n = utf8_step(buf[i:])
            if kind == "valid":
                out += buf[i:i + n]
                i += n
            elif kind == "invalid":
                out += REPLACEMENT
                i += n
            else:  # incomplete
                if final:
                    out += REPLACEMENT
                    i = len(buf)
                break
        self.pending = buf[i:]
        return bytes(out)

    def push(self, token_id):
        if token_id >= len(self.vocab) or self.vocab[token_id][0] in SKIPPED:
            return False, b""
        self.pending += self.decode_bytes[token_id]
        return True, self._drain(final=False)

    def flush(self):
        return self._drain(final=True)


def hexs(raw):
    return raw.hex() if raw else "-"


def canonical(vocab, ids):
    decode_bytes = reference_decode_bytes(vocab)
    blob_len = sum(len(b) for b in decode_bytes)
    lines = [f"vocab={len(vocab)} blob_len={blob_len}"]
    off = 0
    for i, ((kind, _sym), raw) in enumerate(zip(vocab, decode_bytes)):
        lines.append(f"tok {i} kind={kind} off={off} len={len(raw)} "
                     f"hex={hexs(raw)}")
        off += len(raw)
    stream = RefStream(vocab, decode_bytes)
    total = bytearray()
    for step, token_id in enumerate(ids):
        accepted, emit = stream.push(token_id)
        assert len(stream.pending) <= 3, "holdback invariant"
        lines.append(f"stream {step} id={token_id} "
                     f"accepted={str(accepted).lower()} "
                     f"emit={hexs(emit)} pending={len(stream.pending)}")
        total += emit
    emit = stream.flush()
    lines.append(f"flush emit={hexs(emit)} pending={len(stream.pending)}")
    total += emit
    lines.append(f"total emit={hexs(bytes(total))}")

    # Pin the reference to stdlib: same total as incremental decoder
    # over the concatenated accepted bytes (skipped/OOR contribute
    # nothing), flushed at the end.
    accepted_bytes = b"".join(
        decode_bytes[i] for i in ids
        if i < len(vocab) and vocab[i][0] not in SKIPPED)
    dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
    stdlib_total = (dec.decode(accepted_bytes)
                    + dec.decode(b"", final=True)).encode("utf-8")
    assert bytes(total) == stdlib_total, (
        "reference stream != codecs incremental decoder:\n"
        f"  ref:    {bytes(total)!r}\n  stdlib: {stdlib_total!r}")
    return "\n".join(lines) + "\n"


def build_ids(tok, vocab):
    sym_id = {}
    for i, (_kind, sym) in enumerate(vocab):
        sym_id.setdefault(sym, i)
    ids = []
    # Merged tokens + every skipped kind + unknown + byte tokens.
    ids += [sym_id["hello"], sym_id["Ġworld"], sym_id["Ġthe"],
            sym_id["<|im_end|>"], sym_id["<|user_defined|>"],
            sym_id["<unused_0>"], sym_id["<unk>"],
            sym_id["<0x41>"], sym_id["<0x00>"]]
    # Multibyte text one byte per token (byte-symbol id == byte
    # value): every character split across token boundaries.
    ids += list("héllo 🌍 שלום".encode("utf-8"))
    # 3+1 split of a 4-byte sequence.
    ids += [0xF0, 0x9F, 0x8C, 0x8D]
    # Invalid sequences, '|'-separated (0x7C): invalid leads,
    # incomplete-then-ASCII, surrogate, overlong, lone continuations,
    # out-of-range F4/E0 second bytes.
    for raw in (b"\xff\xfe", b"\xe2\x82(", b"\xed\xa0\x80", b"\xc0\xaf",
                b"\x80\x80", b"\xf4\x90\x80\x80", b"\xe0\x80\x80"):
        ids += list(raw) + [0x7C]
    # Extra tokens: incomplete-euro token completed by next byte,
    # then the invalid-bytes tokens, then a lowercase byte token.
    euro_head = len(vocab) - 4
    ids += [euro_head, 0xAC, euro_head + 1, 0x7C, euro_head + 2, 0x7C,
            euro_head + 3, 0x7C, sym_id["<0xff>"], 0x7C]
    # Out-of-vocab ids: rejected, emit nothing.
    ids += [len(vocab) + 100, 999999]
    # Trailing incomplete sequence: flush must emit one U+FFFD.
    ids += [0xE2, 0x82]
    return ids


def run_binary(vocab_text, ids_text):
    with tempfile.TemporaryDirectory() as tmp:
        vocab_path = os.path.join(tmp, "vocab.txt")
        ids_path = os.path.join(tmp, "ids.txt")
        with open(vocab_path, "w", encoding="utf-8") as f:
            f.write(vocab_text)
        with open(ids_path, "w", encoding="utf-8") as f:
            f.write(ids_text)
        return subprocess.run([BIN, vocab_path, ids_path],
                              capture_output=True, text=True)


def vocab_text(vocab):
    return "".join(f"{kind}\t{sym}\n" for kind, sym in vocab)


def main():
    if not os.path.exists(BIN):
        print(f"missing {BIN}; run ./build.sh first")
        return 1
    tok, vocab = build_vocab()
    ids = build_ids(tok, vocab)
    failures = 0

    # Main diff: full canonical summary vs Python reference.
    expected = canonical(vocab, ids)
    proc = run_binary(vocab_text(vocab), " ".join(map(str, ids)) + "\n")
    if proc.returncode != 0:
        print(f"FAIL main: exit {proc.returncode}\n{proc.stderr}")
        failures += 1
    elif proc.stdout != expected:
        print("FAIL main: stdout diff vs Python reference")
        print("".join(difflib.unified_diff(
            expected.splitlines(True), proc.stdout.splitlines(True),
            "python", "rattle")))
        failures += 1
    else:
        print(f"main diff ok: vocab={len(vocab)} ids={len(ids)} "
              f"lines={len(expected.splitlines())}")

    # Empty vocab + out-of-vocab id: streams nothing, flush empty.
    proc = run_binary("", "0\n")
    want = ("vocab=0 blob_len=0\n"
            "stream 0 id=0 accepted=false emit=- pending=0\n"
            "flush emit=- pending=0\n"
            "total emit=-\n")
    if proc.returncode != 0 or proc.stdout != want:
        print(f"FAIL empty vocab: exit {proc.returncode}\n"
              f"{proc.stdout}{proc.stderr}")
        failures += 1
    else:
        print("empty vocab ok")

    # Rejection parity: each must exit 1 with an "error: " line.
    good_ids = "0\n"
    reject_cases = [
        ("invalid symbol codepoint", "1\t€\n", good_ids),
        ("symbol with literal space", "1\ta b\n", good_ids),
        ("malformed byte token", "6\t<0xZZ>\n", good_ids),
        ("byte token wrong shape", "6\tabc\n", good_ids),
        ("token_type 0", "0\ta\n", good_ids),
        ("token_type 9", "9\ta\n", good_ids),
        ("token_type negative", "-1\ta\n", good_ids),
        ("vocab line no tab", "1a\n", good_ids),
        ("vocab bad token_type", "x\ta\n", good_ids),
        ("vocab empty line", "1\ta\n\n1\tb\n", good_ids),
        ("ids garbage", "1\ta\n", "0 x\n"),
        ("ids negative", "1\ta\n", "-1\n"),
    ]
    for name, vtext, itext in reject_cases:
        proc = run_binary(vtext, itext)
        if proc.returncode != 1 or not proc.stderr.startswith("error: "):
            print(f"FAIL reject {name}: exit {proc.returncode} "
                  f"stderr={proc.stderr!r}")
            failures += 1
    print(f"rejection cases ok: {len(reject_cases)}")

    # Seeded streaming fuzz: random id sequences (byte tokens,
    # merged, skipped kinds, invalid-byte tokens, out-of-vocab)
    # vs stdlib incremental decoder; holdback never exceeds 3.
    decode_bytes = reference_decode_bytes(vocab)
    rng = random.Random(20261226)
    fuzz_runs = 200
    for run in range(fuzz_runs):
        fids = [rng.randrange(len(vocab) + 5)
                for _ in range(rng.randrange(0, 40))]
        proc = run_binary(vocab_text(vocab),
                          " ".join(map(str, fids)) + "\n")
        if proc.returncode != 0:
            print(f"FAIL fuzz {run}: exit {proc.returncode}\n{proc.stderr}")
            failures += 1
            break
        total_line = proc.stdout.splitlines()[-1]
        got = bytes.fromhex(total_line.split("emit=")[1].replace("-", ""))
        accepted = b"".join(
            decode_bytes[i] for i in fids
            if i < len(vocab) and vocab[i][0] not in SKIPPED)
        dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        want_total = (dec.decode(accepted)
                      + dec.decode(b"", final=True)).encode("utf-8")
        pendings = [int(line.rsplit("pending=", 1)[1])
                    for line in proc.stdout.splitlines()
                    if line.startswith("stream ")]
        if got != want_total or (pendings and max(pendings) > 3):
            print(f"FAIL fuzz {run}: ids={fids}\n  got  {got!r}\n"
                  f"  want {want_total!r} max_pending="
                  f"{max(pendings) if pendings else 0}")
            failures += 1
            break
    else:
        print(f"streaming fuzz ok: {fuzz_runs} seeded sequences")

    if failures:
        print(f"{failures} FAILURE(S)")
        return 1
    print("ALL DIFF CHECKS PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
