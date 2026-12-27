#!/usr/bin/env python3
"""GGUF parser fuzz for engine-v17: mutate header/metadata/tensor-info of a
model copy (or truncate), run engine --gen 1 with timeout + RLIMIT_AS.
Clean reject = exit>0, no signal. Crash = signal. Hang = timeout.
Accepted (exit 0) is reported, not auto-fail: some mutations are inert
(e.g. general.name) or produce a different-but-loadable config."""
import json, os, random, resource, shutil, struct, subprocess, sys, time

MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
ENGINE = os.path.expanduser("~/workspace/llm.rattle-build/engine_v17")
HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(HERE, "tmp.gguf")
TIMEOUT = 40
RLIMIT_AS = 3_500_000_000

def parse_offsets(d):
    """Return {kv_key: value_offset}, kv_end, first tensor info offsets."""
    nt, nkv = struct.unpack("<QQ", d[8:24])
    off, kv = 24, {}
    sizes = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    for _ in range(nkv):
        ln, = struct.unpack("<Q", d[off:off+8]); off += 8
        key = d[off:off+ln].decode(); off += ln
        t, = struct.unpack("<I", d[off:off+4]); off += 4
        kv[key] = (off, t)
        if t == 8:
            ln, = struct.unpack("<Q", d[off:off+8]); off += 8 + ln
        elif t == 9:
            et, cnt = struct.unpack("<IQ", d[off:off+12]); off += 12
            if et == 8:
                for _ in range(cnt):
                    ln, = struct.unpack("<Q", d[off:off+8]); off += 8 + ln
            else:
                off += sizes[et] * cnt
        else:
            off += sizes[t]
    # first tensor info
    info = off
    ln, = struct.unpack("<Q", d[off:off+8]); off += 8 + ln
    nd_off = off; nd, = struct.unpack("<I", d[off:off+4]); off += 4
    dims_off = off; off += 8 * nd
    return kv, info, nd_off, dims_off, off  # off = type field of tensor0

def u32(v): return struct.pack("<I", v & 0xFFFFFFFF)
def u64(v): return struct.pack("<Q", v & 0xFFFFFFFFFFFFFFFF)
def f32(v): return struct.pack("<f", v)

def build_cases(kv, info, nd_off, dims_off, type_off, size):
    K = lambda k: kv[k][0]
    cases = []  # (name, [(offset, bytes)], truncate_to_or_None)
    def C(name, edits, trunc=None): cases.append((name, edits, trunc))
    for n in [0, 3, 4, 8, 16, 24, 100, 1000, 5933927, 5933950, 6000000, size//2, size-1]:
        C(f"trunc_{n}", [], n)
    C("magic_bad", [(0, b"GGUX")]); C("magic_zero", [(0, b"\0\0\0\0")])
    for v in [0, 1, 2, 4, 999, 0xFFFFFFFF]: C(f"version_{v}", [(4, u32(v))])
    for v in [0, 1, 309, 311, 100000, 2**60]: C(f"tensor_count_{v}", [(8, u64(v))])
    for v in [0, 1, 31, 33, 100000, 2**60]: C(f"kv_count_{v}", [(16, u64(v))])
    C("arch_qwen2", [(K("general.architecture")+8, b"qwen2")])
    C("arch_llama", [(K("general.architecture")+8, b"llama")])
    C("arch_len_huge", [(K("general.architecture"), u64(2**40))])
    C("name_mutated_inert", [(K("general.name")+8, b"Xwen3-0.6B")])
    arch = {
        "qwen3.block_count": [0, 1, 27, 29, 1000, 0xFFFFFFFF],
        "qwen3.context_length": [0, 1, 16, 2**31, 0xFFFFFFFF],
        "qwen3.embedding_length": [0, 512, 1025, 0xFFFFFFFF],
        "qwen3.feed_forward_length": [0, 1024, 0xFFFFFFFF],
        "qwen3.attention.head_count": [0, 15, 17, 0xFFFFFFFF],
        "qwen3.attention.head_count_kv": [0, 9, 16, 0xFFFFFFFF],
        "qwen3.attention.key_length": [0, 64, 129],
        "qwen3.attention.value_length": [0, 64, 129],
        "tokenizer.ggml.eos_token_id": [0, 151936, 0xFFFFFFFF],
        "tokenizer.ggml.padding_token_id": [0xFFFFFFFF],
        "general.file_type": [0, 99],
        "general.quantization_version": [0, 99],
    }
    for key, vals in arch.items():
        for v in vals: C(f"{key}={v}", [(K(key), u32(v))])
    for key in ["qwen3.rope.freq_base", "qwen3.attention.layer_norm_rms_epsilon"]:
        for name, v in [("zero",0.0),("neg",-1.0),("nan",float("nan")),("inf",float("inf"))]:
            C(f"{key}={name}", [(K(key), f32(v))])
    # array counts: value = elem_type u32 + count u64
    for key in ["tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.merges"]:
        for v in [0, 1, 151935, 2**50]:
            C(f"{key}.count={v}", [(K(key)+4, u64(v))])
    C("tokens_elemtype_99", [(K("tokenizer.ggml.tokens"), u32(99))])
    C("chat_template_len_huge", [(K("tokenizer.chat_template"), u64(2**40))])
    # tensor0 info: output_norm.weight dims(1024) type0 offset0
    C("tensor0_name_mutated", [(info+8, b"Xutput_norm.weight")])
    C("tensor0_ndims_0", [(nd_off, u32(0))]); C("tensor0_ndims_5", [(nd_off, u32(5))])
    C("tensor0_dim_0", [(dims_off, u64(0))]); C("tensor0_dim_512", [(dims_off, u64(512))])
    C("tensor0_dim_huge", [(dims_off, u64(2**50))])
    C("tensor0_type_99", [(type_off, u32(99))]); C("tensor0_type_14", [(type_off, u32(14))])
    C("tensor0_offset_huge", [(type_off+4, u64(2**50))])
    C("tensor0_offset_1", [(type_off+4, u64(1))])
    rng = random.Random(206)
    for i in range(16):
        pos = rng.randrange(24, 800)
        C(f"randflip_{i}_@{pos}", [(pos, bytes([rng.randrange(256)]))])
    return cases

def run_case(name, edits, trunc):
    # Sparse mutated file: real 8MB header prefix (all KV + tensor infos),
    # zero tensor data. Parser/load validation exercised; accepted cases
    # generate from zero weights (verdict only, output meaningless).
    size = os.path.getsize(MODEL)
    with open(MODEL, "rb") as src:
        head = src.read(8_000_000)
    with open(TMP, "wb") as dst:
        dst.write(head)
        dst.truncate(trunc if trunc is not None else size)
    if edits:
        with open(TMP, "r+b") as f:
            for off, data in edits:
                f.seek(off); f.write(data)
    def limits():
        resource.setrlimit(resource.RLIMIT_AS, (RLIMIT_AS, RLIMIT_AS))
        resource.setrlimit(resource.RLIMIT_CPU, (TIMEOUT, TIMEOUT))
    t0 = time.time()
    try:
        p = subprocess.run(["taskset", "-c", "3", ENGINE, TMP, "--raw",
                            "--prompt", "Hi", "--gen", "1"],
                           capture_output=True, text=True, timeout=TIMEOUT,
                           preexec_fn=limits)
        rc, out = p.returncode, (p.stdout + p.stderr)
        verdict = "accepted" if rc == 0 else ("crash" if rc < 0 else "clean_reject")
    except subprocess.TimeoutExpired as e:
        rc, out, verdict = None, ((e.stdout or b"") + (e.stderr or b"")).decode(errors="replace"), "timeout"
    dt = time.time() - t0
    tail = [l for l in out.splitlines() if l.strip()][-1][:160] if out.strip() else ""
    os.unlink(TMP)
    return {"case": name, "verdict": verdict, "rc": rc, "secs": round(dt, 2), "tail": tail}

def main():
    with open(MODEL, "rb") as f:
        head = f.read(8_000_000)
    kv, info, nd_off, dims_off, type_off = parse_offsets(head)
    cases = build_cases(kv, info, nd_off, dims_off, type_off, os.path.getsize(MODEL))
    only = sys.argv[1] if len(sys.argv) > 1 else None
    results = []
    for name, edits, trunc in cases:
        if only and only not in name: continue
        r = run_case(name, edits, trunc)
        results.append(r)
        print(f"{r['verdict']:12s} rc={r['rc']} {r['secs']:5.2f}s {name} :: {r['tail']}", flush=True)
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(results, f, indent=1)
    from collections import Counter
    print(Counter(r["verdict"] for r in results), "total", len(results))

if __name__ == "__main__":
    main()
