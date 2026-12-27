#!/usr/bin/env python3
"""GGUF fuzz round 2 (s237): the two s206 gaps.
(a) Consistent-but-wrong shape sets: metadata AND every affected tensor
    dim mutated together, so dims-vs-metadata checks pass by construction;
    what remains is divisibility/GQA/rope/extent validation (or acceptance
    of a different-but-loadable config).
(b) Tensor-info records beyond tensor0: token_embd, blk.0 attn_q,
    blk.13 ffn_down (Q6_K), blk.27 ffn_up (last), blk.27 attn_q_norm,
    plus name/offset swaps and duplicate names.
Same sparse-file method/verdicts as fuzz.py; timeout 60 s (load contention)."""
import json, os, resource, struct, subprocess, sys, time
from collections import Counter

MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
ENGINE = os.path.expanduser("~/workspace/llm.rattle-build/engine_v17")
HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(HERE, "tmp2.gguf")
TIMEOUT = 60
RLIMIT_AS = 3_500_000_000

def parse(d):
    nt, nkv = struct.unpack("<QQ", d[8:24])
    off, kv = 24, {}
    sizes = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    for _ in range(nkv):
        ln, = struct.unpack("<Q", d[off:off+8]); off += 8
        key = d[off:off+ln].decode(); off += ln
        t, = struct.unpack("<I", d[off:off+4]); off += 4
        kv[key] = off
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
    tensors = {}
    for _ in range(nt):
        ln, = struct.unpack("<Q", d[off:off+8]); off += 8
        name_off = off; name = d[off:off+ln].decode(); off += ln
        nd_off = off; nd, = struct.unpack("<I", d[off:off+4]); off += 4
        dims_off = [off + 8*i for i in range(nd)]
        dims = struct.unpack(f"<{nd}Q", d[off:off+8*nd]); off += 8*nd
        type_off = off; typ, = struct.unpack("<I", d[off:off+4]); off += 4
        offset_off = off; offset, = struct.unpack("<Q", d[off:off+8]); off += 8
        tensors[name] = dict(name_off=name_off, nd_off=nd_off, dims_off=dims_off,
                             dims=dims, type_off=type_off, typ=typ,
                             offset_off=offset_off, offset=offset)
    return kv, tensors

def u32(v): return struct.pack("<I", v & 0xFFFFFFFF)
def u64(v): return struct.pack("<Q", v & 0xFFFFFFFFFFFFFFFF)
def f32(v): return struct.pack("<f", v)

def build_cases(kv, T, size):
    cases = []
    def C(name, edits): cases.append((name, edits))
    def meta(key, v): return (kv[key], u32(v))
    def dim(name, i, v): return (T[name]["dims_off"][i], u64(v))
    def role(suffix):
        return [n for n in T if n == suffix or n.endswith("." + suffix)]
    def dims_all(suffix, i, v): return [dim(n, i, v) for n in role(suffix)]

    # --- (a) consistent-but-wrong shape sets ---
    def emb(v):
        e = [meta("qwen3.embedding_length", v)]
        e += dims_all("token_embd.weight", 0, v) + dims_all("output_norm.weight", 0, v)
        for s in ["attn_norm.weight", "ffn_norm.weight"]:
            e += dims_all(s, 0, v)
        for s in ["attn_q.weight", "attn_k.weight", "attn_v.weight",
                  "ffn_gate.weight", "ffn_up.weight"]:
            e += dims_all(s, 0, v)
        e += dims_all("attn_output.weight", 1, v) + dims_all("ffn_down.weight", 1, v)
        return e
    for v in [512, 768, 1000, 2048]: C(f"consistent_emb{v}", emb(v))
    def ff(v):
        e = [meta("qwen3.feed_forward_length", v)]
        e += dims_all("ffn_gate.weight", 1, v) + dims_all("ffn_up.weight", 1, v)
        e += dims_all("ffn_down.weight", 0, v)
        return e
    for v in [1536, 1000, 6144]: C(f"consistent_ff{v}", ff(v))
    def heads(v):  # key_length 128: q rows / output cols = v*128
        return [meta("qwen3.attention.head_count", v)] \
            + dims_all("attn_q.weight", 1, v*128) \
            + dims_all("attn_output.weight", 0, v*128)
    for v in [8, 15, 32]: C(f"consistent_heads{v}", heads(v))
    def kvheads(v):  # k/v rows = v*128; v=32 > heads=16 (GQA group < 1)
        return [meta("qwen3.attention.head_count_kv", v)] \
            + dims_all("attn_k.weight", 1, v*128) \
            + dims_all("attn_v.weight", 1, v*128)
    for v in [4, 16, 32]: C(f"consistent_kvheads{v}", kvheads(v))
    def keyval(k, v):
        e = [meta("qwen3.attention.key_length", k),
             meta("qwen3.attention.value_length", v)]
        e += dims_all("attn_q.weight", 1, 16*k)
        e += dims_all("attn_k.weight", 1, 8*k)
        e += dims_all("attn_v.weight", 1, 8*v)
        e += dims_all("attn_output.weight", 0, 16*v)
        e += dims_all("attn_q_norm.weight", 0, k)
        e += dims_all("attn_k_norm.weight", 0, k)
        return e
    C("consistent_keyval64", keyval(64, 64))
    C("consistent_keyval256", keyval(256, 256))
    C("consistent_key129", keyval(129, 128))     # odd head dim, rope pairs?
    C("consistent_value64only", keyval(128, 64))
    # block_count 27 + blk.27 renamed onto blk.26 (duplicates, no blk.27)
    e = [meta("qwen3.block_count", 27)]
    e += [(T[n]["name_off"]+5, b"6") for n in T if n.startswith("blk.27.")]
    C("consistent_block27_dup26", e)

    # --- semantic swaps: same dims/type, wrong meaning ---
    def name_char(name, i, ch): return (T[name]["name_off"]+i, ch)
    # blk.0.attn_k.weight: index 11 is k/v/q letter
    C("swap_k_v_names_blk0", [name_char("blk.0.attn_k.weight", 11, b"v"),
                              name_char("blk.0.attn_v.weight", 11, b"k")])
    C("swap_q_k_names_blk0", [name_char("blk.0.attn_q.weight", 11, b"k"),
                              name_char("blk.0.attn_k.weight", 11, b"q")])
    def swap_offsets(a, b):
        return [(T[a]["offset_off"], u64(T[b]["offset"])),
                (T[b]["offset_off"], u64(T[a]["offset"]))]
    C("swap_gate_up_offsets_blk0",
      swap_offsets("blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"))
    C("swap_k_v_offsets_blk0",
      swap_offsets("blk.0.attn_k.weight", "blk.0.attn_v.weight"))
    C("dup_name_blk1q_as_blk0q", [name_char("blk.1.attn_q.weight", 4, b"0")])
    C("rename_blk27q_as_blk28q", [name_char("blk.27.attn_q.weight", 5, b"8")])
    C("all_offsets_zero", [(t["offset_off"], u64(0)) for t in T.values()])
    C("all_offsets_plus32", [(t["offset_off"], u64(t["offset"]+32))
                             for t in T.values()])

    # --- (b) tensor-info beyond tensor0 ---
    def typ(name, v): return (T[name]["type_off"], u32(v))
    def off(name, v): return (T[name]["offset_off"], u64(v))
    te = "token_embd.weight"
    C("embd_dim1_minus1", [dim(te, 1, 151935)])
    C("embd_type_q4k", [typ(te, 12)])            # was Q6_K (14)
    C("embd_offset_plus32", [off(te, T[te]["offset"]+32)])
    C("embd_ndims1", [(T[te]["nd_off"], u32(1))])
    q = "blk.0.attn_q.weight"
    C("blk0q_dims_swap", [dim(q, 0, 2048), dim(q, 1, 1024)])
    C("blk0q_type_q6k", [typ(q, 14)])            # was Q4_K (12)
    C("blk0q_offset_alias_k", [off(q, T["blk.0.attn_k.weight"]["offset"])])
    C("blk0q_offset_plus1", [off(q, T[q]["offset"]+1)])
    dn = "blk.13.ffn_down.weight"                # Q6_K layer
    C("blk13down_dims_swap", [dim(dn, 0, 1024), dim(dn, 1, 3072)])
    C("blk13down_type_q4k", [typ(dn, 12)])
    C("blk13down_dim0_half", [dim(dn, 0, 1536)])
    C("blk13down_offset_beyond_eof", [off(dn, size)])
    up = "blk.27.ffn_up.weight"                  # last tensor
    C("blk27up_dims_swap", [dim(up, 0, 3072), dim(up, 1, 1024)])
    C("blk27up_type_q6k", [typ(up, 14)])
    C("blk27up_offset_at_eof", [off(up, size - 4096)])
    C("blk27up_offset_huge", [off(up, 2**50)])
    qn = "blk.27.attn_q_norm.weight"
    C("blk27qnorm_dim64", [dim(qn, 0, 64)])
    C("blk27qnorm_dim256", [dim(qn, 0, 256)])
    C("blk27qnorm_type_q4k", [typ(qn, 12)])      # was F32 (0)
    C("blk27qnorm_offset_plus4", [off(qn, T[qn]["offset"]+4)])

    # metadata boundaries left by s206 range checks (0,1e30) / (0,1)
    C("rope_freq_1e30", [(kv["qwen3.rope.freq_base"], f32(1e30))])
    C("rope_freq_tiny", [(kv["qwen3.rope.freq_base"], f32(1e-30))])
    C("rms_eps_0.999", [(kv["qwen3.attention.layer_norm_rms_epsilon"], f32(0.999))])
    C("rms_eps_1.0", [(kv["qwen3.attention.layer_norm_rms_epsilon"], f32(1.0))])
    return cases

def run_case(name, edits):
    size = os.path.getsize(MODEL)
    with open(MODEL, "rb") as src:
        head = src.read(8_000_000)
    with open(TMP, "wb") as dst:
        dst.write(head); dst.truncate(size)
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
    kv, tensors = parse(head)
    cases = build_cases(kv, tensors, os.path.getsize(MODEL))
    only = sys.argv[1] if len(sys.argv) > 1 else None
    results = []
    for name, edits in cases:
        if only and only not in name: continue
        r = run_case(name, edits)
        results.append(r)
        print(f"{r['verdict']:12s} rc={r['rc']} {r['secs']:5.2f}s {name} :: {r['tail']}", flush=True)
    with open(os.path.join(HERE, "results2.json"), "w") as f:
        json.dump(results, f, indent=1)
    print(Counter(r["verdict"] for r in results), "total", len(results))

if __name__ == "__main__":
    main()
