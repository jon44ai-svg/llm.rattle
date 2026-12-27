#!/usr/bin/env python3
"""s220 CI fuzz smoke: fast subsets of fuzz-tokenizer (s207) and the
GGUF parser fuzz (s206), runnable in the python CI job -- no model,
no compiler, deterministic seeds, seconds not minutes.

Tokenizer: synthetic byte vocab (256 byte symbols + a few merges +
control specials) through tokenizer/encode/reference.py on the s207
curated corpus + 300 seeded fuzz texts. Gates: exact roundtrip,
pretokenize partitions, deterministic, no special id produced.
This does NOT replace the real-vocab s207 run (fuzz-tokenizer/run.sh).

GGUF: seeded mutations (truncations, single-byte flips, targeted
corruptions) of a tiny synthetic GGUF built here (the 4.8 MB file in
loader/gguf/test_gguf_ref.py is too slow to rebuild per mutation)
through gguf_ref.parse. Gate: every case either parses with sane
invariants or raises GgufError -- never another exception, never a
hang/giant allocation (parser bounds counts by remaining bytes).
This does NOT replace the engine-binary s206 fuzz (fuzz-gguf/).

s269 strict subset: duplicate metadata key, duplicate tensor
name, and overlapping tensor extents (s240 P1 checks) must
clean-reject through gguf_ref; adjacent extents must parse.
Pins the reference semantics the ggufstrict engine candidate
ports; engine-binary probes stay in engine-v18-ggufstrict/.

Usage: python3 tools/check_fuzz.py   (exit 0 iff all pass)
"""
import importlib.util
import os
import random
import struct
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "loader", "gguf"))
sys.path.insert(0, os.path.join(ROOT, "tokenizer", "encode"))
import gguf_ref  # noqa: E402
from reference import BYTE2UNI, ReferenceEncoder, pretokenize  # noqa: E402


def _load(name, relpath):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(ROOT, relpath))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def synthetic_encoder():
    symbols = [BYTE2UNI[b] for b in range(256)]
    kinds = [1] * 256  # NORMAL
    merges = [("h", "e"), ("he", "l"), ("hel", "l"), ("hell", "o"),
              (BYTE2UNI[32], "t"), (BYTE2UNI[32] + "t", "he")]
    for a, b in merges:
        symbols.append(a + b)
        kinds.append(1)
    for special in ("<|im_start|>", "<|im_end|>", "<|endoftext|>"):
        symbols.append(special)
        kinds.append(3)  # CONTROL: encode() must never produce these
    return ReferenceEncoder(symbols, kinds, merges), kinds


def check_tokenizer(texts, enc, kinds):
    failures = []
    for text in texts:
        ids = enc.encode(text)
        problems = []
        if enc.decode_bytes(ids) != text.encode("utf-8"):
            problems.append("roundtrip")
        if any(kinds[i] not in (1, 2) for i in ids):
            problems.append("special-id-produced")
        if "".join(pretokenize(text)) != text:
            problems.append("pretokenize-partition")
        if enc.encode(text) != ids:
            problems.append("nondeterministic")
        if problems and len(failures) < 10:
            failures.append(f"tokenizer {problems} {text!r:.120}")
    return failures


def tiny_gguf():
    """Minimal valid GGUF v3: 7 KV (str/u32/f32/bool/arr), 2 tensors
    (Q4_K + F32), alignment 32. ~2 KB, built instantly."""
    def s(text):
        raw = text.encode()
        return struct.pack("<Q", len(raw)) + raw
    U32, F32, BOOL, STR, ARR = 4, 6, 7, 8, 9
    meta = b"".join([
        s("general.architecture") + struct.pack("<I", STR) + s("qwen3"),
        s("general.alignment") + struct.pack("<II", U32, 32),
        s("qwen3.block_count") + struct.pack("<II", U32, 2),
        s("qwen3.attention.layer_norm_rms_epsilon")
        + struct.pack("<If", F32, 1e-6),
        s("tokenizer.ggml.tokens") + struct.pack("<IIQ", ARR, STR, 3)
        + s("<unk>") + s("hello") + s(" world"),
        s("tokenizer.ggml.token_type") + struct.pack("<IIQ", ARR, U32, 3)
        + struct.pack("<III", 3, 1, 1),
        s("tokenizer.ggml.add_bos_token") + struct.pack("<IB", BOOL, 0),
    ])
    # (name, dims, type_id): Q4_K (256,4)=576 B, F32 (256,)=1024 B.
    spec = [("token_embd.weight", (256, 4), 12),
            ("output_norm.weight", (256,), 0)]
    infos, offset = b"", 0
    for name, dims, tid in spec:
        size = gguf_ref.tensor_byte_size(name, dims, tid)
        infos += (s(name) + struct.pack("<I", len(dims))
                  + b"".join(struct.pack("<Q", d) for d in dims)
                  + struct.pack("<IQ", tid, offset))
        offset = (offset + size + 31) // 32 * 32
    header = b"GGUF" + struct.pack("<IQQ", 3, len(spec), 7) + meta + infos
    pad = (-len(header)) % 32
    return header + b"\x00" * pad + bytes(offset)


def gguf_cases(base):
    rng = random.Random(220)
    cases = [("base", base, True),
             ("corrupt-magic", b"NOPE" + base[4:], False),
             ("corrupt-version",
              base[:4] + struct.pack("<I", 1) + base[8:], False),
             ("corrupt-kv_count",
              base[:16] + struct.pack("<Q", 1 << 60) + base[24:], False),
             ("corrupt-tensor_count",
              base[:8] + struct.pack("<Q", 1 << 40) + base[16:], False),
             ("corrupt-truncate", base[:-10], False)]
    # Truncations across header/metadata/tensor-info/data.
    cuts = list(range(0, 64)) + list(range(64, len(base), 37)) \
        + [len(base) - 2, len(base) - 1]
    cases += [(f"truncate-{n}", base[:n], None) for n in cuts]
    # Seeded single-byte flips (flips in tensor data legitimately
    # still parse; flips elsewhere must reject cleanly or parse sane).
    for i in range(300):
        pos = rng.randrange(len(base))
        mutated = bytearray(base)
        mutated[pos] ^= 1 << rng.randrange(8)
        cases.append((f"flip-{i}@{pos}", bytes(mutated), None))
    return cases


def strict_cases():
    """s269: s240 duplicate/overlap semantics on tiny synthetic GGUFs."""
    def s(text):
        raw = text.encode()
        return struct.pack("<Q", len(raw)) + raw
    U32, STR = 4, 8
    def build(meta, tensors):
        infos, end = b"", 0
        for name, dims, tid, offset in tensors:
            infos += (s(name) + struct.pack("<I", len(dims))
                      + b"".join(struct.pack("<Q", d) for d in dims)
                      + struct.pack("<IQ", tid, offset))
            end = max(end, offset + gguf_ref.tensor_byte_size(name, dims, tid))
        header = (b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))
                  + b"".join(meta) + infos)
        pad = (-len(header)) % 32
        return header + b"\x00" * pad + bytes(end)
    arch = s("general.architecture") + struct.pack("<I", STR) + s("qwen3")
    align = s("general.alignment") + struct.pack("<II", U32, 32)
    # F32 (256,) = 1024 B each; offsets 0/1024 adjacent, 0/0 overlap.
    a = ("a.weight", (256,), 0, 0)
    return [
        ("strict-adjacent-ok", build([arch, align],
            [a, ("b.weight", (256,), 0, 1024)]), True),
        ("strict-duplicate-kv", build([arch, arch], [a]), False),
        ("strict-duplicate-tensor", build([arch, align],
            [a, ("a.weight", (256,), 0, 1024)]), False),
        ("strict-overlap-alias", build([arch, align],
            [a, ("b.weight", (256,), 0, 0)]), False),
        ("strict-overlap-partial", build([arch, align],
            [a, ("b.weight", (256,), 0, 512)]), False),
    ]


def check_gguf(cases):
    failures, parsed, rejected = [], 0, 0
    for label, blob, must_parse in cases:
        try:
            g = gguf_ref.parse(blob)
        except gguf_ref.GgufError:
            rejected += 1
            if must_parse and len(failures) < 10:
                failures.append(f"gguf {label}: rejected, must parse")
            continue
        except Exception as e:  # noqa: BLE001 - that is the gate
            if len(failures) < 10:
                failures.append(f"gguf {label}: {type(e).__name__}: {e}")
            continue
        parsed += 1
        if must_parse is False and len(failures) < 10:
            failures.append(f"gguf {label}: parsed, must reject")
        sane = (g.alignment >= 1 and g.alignment & (g.alignment - 1) == 0
                and g.data_start <= len(blob)
                and all(g.data_start + t.offset + t.byte_size <= len(blob)
                        for t in g.tensors))
        if not sane and len(failures) < 10:
            failures.append(f"gguf {label}: parsed with insane invariants")
    return failures, parsed, rejected


def main():
    t0 = time.perf_counter()
    fuzz_tok = _load("fuzz_roundtrip", "fuzz-tokenizer/fuzz_roundtrip.py")
    texts = fuzz_tok.CURATED + fuzz_tok.fuzz_corpus(random.Random(220), 300)
    enc, kinds = synthetic_encoder()
    failures = check_tokenizer(texts, enc, kinds)
    print(f"tokenizer smoke: {len(texts)} texts, "
          f"{'FAIL' if failures else 'ok'}")

    cases = gguf_cases(tiny_gguf()) + strict_cases()
    g_failures, parsed, rejected = check_gguf(cases)
    failures += g_failures
    print(f"gguf smoke: {len(cases)} cases, {parsed} parsed, "
          f"{rejected} clean-rejected, {'FAIL' if g_failures else 'ok'}")

    for f in failures:
        print("FAIL:", f)
    print(f"{'FAIL' if failures else 'ALL PASS'} "
          f"in {time.perf_counter() - t0:.1f}s")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
