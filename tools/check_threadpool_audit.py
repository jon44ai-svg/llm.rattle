#!/usr/bin/env python3
"""s136/s140 gate: threadpool design + false-sharing audit drift check.

Static, stdlib only, no compiler/model. Pins the exact facts the
two design/audit docs rest on:

- docs/THREADPOOL-DESIGN.md and docs/FALSE-SHARING-AUDIT.md exist,
  are linked from docs/INDEX.md, and carry the gate pins.
- engine-threaded2/engine.rt Pool: source field order and the
  repr(Rust) padding layout the audit's offset table quotes (FS-1);
  if Pool gains a repr(...) or a field, the audit must be updated.
- engine-threaded2 pool protocol needles (generation/done/parked/
  main_parked SeqCst Dekker pairs, the three park/done RMW sites).
- archive/engine-v19-full-combine-strict/engine.rt: the kernels named in
  the THREADPOOL-DESIGN work-unit table, the activation/KV buffer
  allocation and write-layout needles the audit quotes, and the
  tlane `vec!` scratch and Q4 parity-fill needles (FS-6, FS-9).
- The line-boundary arithmetic (64 B line): unit bytes are 64 B
  multiples from base; misaligned 512 B / 256 B KV vectors span
  9 / 5 lines; the 12.5% / 25% KV write-line figures.

Run: python3 tools/check_threadpool_audit.py (exit 0 iff all PASS).
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
LINE = 64

# Source-order Pool fields the FS-1 offset table quotes, with byte
# sizes. Up to `chunk` (Mutexes/stats follow and are not pinned).
POOL_FIELDS = [
    ("n", 8), ("min_bytes", 8), ("spin", 8),
    ("generation", 8), ("_pad1", 56),
    ("done", 8), ("_pad2", 56),
    ("shutdown", 8), ("parked", 8), ("main_parked", 8),
    ("kind", 8), ("w_ptr", 8), ("w_len", 8), ("acts_ptr", 8),
    ("out_ptr", 8), ("rows", 8), ("cols", 8), ("t_count", 8),
    ("type_id", 8), ("units", 8), ("chunk", 8),
]
DOC_OFFSETS = {
    "n": (0, 8), "generation": (24, 32), "done": (88, 96),
    "shutdown": (152, 160), "parked": (160, 168),
    "main_parked": (168, 176), "kind": (176, 184),
    "chunk": (256, 264),
}

THREADED2_NEEDLES = [
    "struct Pool {",
    "fn pool_new(",
    "fn pool_run(",
    "fn pool_exec(",
    "fn pool_worker(",
    "fn pool_start(",
    "fn pool_shutdown(",
    "pool.parked.fetch_add(1, Ordering::SeqCst);",
    "pool.parked.fetch_add(18446744073709551615,",
    "pool.done.fetch_add(1, Ordering::SeqCst);",
    "pool.main_parked.store(1, Ordering::SeqCst);",
    "pool.main_parked.store(0, Ordering::SeqCst);",
    "pool.generation.store(g + 1, Ordering::SeqCst);",
]

V19_KERNELS = [
    "fn matvec_q(", "fn matvec_q_rep(", "fn matvec_rep(",
    "fn matvec_nib64_q4(", "fn matvec_r32_q6(",
    "fn argmax_r32_q6(", "fn argmax_masked_simd(",
    "fn matmat_q(", "fn matmat_tlane_q4(", "fn matmat_tlane_q6(",
    "fn matmat_n8_q6(", "fn matmat_n4_q4(",
    "fn matmat_rep_q4(", "fn matmat_rep_q6(", "fn matmat_rep_q6_n8(",
    "fn matmat_any(", "fn qk_norm_rope_kv(",
    "fn fill_q4_groups(", "fn fill_q6_groups(",
]

V19_BUFFER_NEEDLES = [
    # activation + prefill outputs (FS-4, FS-5)
    "let mut logits = vec![0.0f32; vocab];",
    "let mut out_c = vec![0.0f32; max_rows * chunk_t];",
    "out[rg * 64 + 2 * p] = lanes_e[p];",
    "out[rg * 32 + lane] = lanes[lane];",
    "out[r * t_count + t]",
    # KV cache allocation + write base (FS-8)
    "let kv_elems = cfg.layers * nkv * cap * d;",
    "vec![0.0f32; if kv_f16 { 0 } else { kv_elems }]",
    "vec![0u16; if kv_f16 { kv_elems } else { 0 }]",
    "let kvbase = ((li * nkv + j) * cap + pos) * d;",
    "let base = ((li * nkv + j) * cap + pos) * d;",
    "let mut kcache32 =",
    "let mut kcache16 =",
    # per-worker scratch (FS-6)
    "let mut wu_all = [[0i16; 64]; 256];",
    "let mut wc_all = [[0i16; 32]; 256];",
    "let mut s_arr = vec![0i32; t_count];",
    "let mut t_arr = vec![0i32; t_count];",
    # load threads (FS-9)
    "fn group_range(",
    "thread::scope(|scope|",
    # Q4 parity fill: whole group in one thread (FS-9 RMW note)
    "u_out[idx] = u;",
    "u_out[idx] |= u << 4;",
]


def lines(off, nbytes):
    return (off % LINE + nbytes + LINE - 1) // LINE


def fail_collect(fails, cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


def pool_offsets(src):
    """Parse Pool's first-field source order; returns name->offset or None."""
    try:
        head = src[src.index("struct Pool {"):]
        head = head[:head.index("}")]
    except ValueError:
        return None
    order = []
    for raw in head.splitlines()[1:]:
        s = raw.strip()
        if not s or s.startswith("//") or ":" not in s:
            continue
        name = s.split(":", 1)[0].strip()
        if name in ("threads", "main_thread"):
            break
        order.append(name)
    off, out = 0, {}
    sizes = dict(POOL_FIELDS)
    for name in order:
        if name not in sizes:
            return None
        out[name] = off
        off += sizes[name]
    return out


def main():
    fails = []
    design_p = ROOT / "docs" / "THREADPOOL-DESIGN.md"
    audit_p = ROOT / "docs" / "FALSE-SHARING-AUDIT.md"
    t2_p = ROOT / "archive/engine-threaded2" / "engine.rt"
    v19_p = ROOT / "archive" / "engine-v19-full-combine-strict" / "engine.rt"

    fail_collect(fails, design_p.is_file(), "docs/THREADPOOL-DESIGN.md exists")
    fail_collect(fails, audit_p.is_file(), "docs/FALSE-SHARING-AUDIT.md exists")
    if not (design_p.is_file() and audit_p.is_file()
            and t2_p.is_file() and v19_p.is_file()):
        print("missing input file(s); cannot continue")
        return 1

    design = design_p.read_text()
    audit = audit_p.read_text()
    t2 = t2_p.read_text()
    v19 = v19_p.read_text()
    index = (ROOT / "docs" / "INDEX.md").read_text()

    # --- docs gates/pins ---
    for pin in ("6f9867799d6f", "4a9dee8c4031"):
        fail_collect(fails, pin in design,
                     f"THREADPOOL-DESIGN pins gen_sha {pin}")
    fail_collect(fails, "(FALSE-SHARING-AUDIT.md)" in design,
                 "THREADPOOL-DESIGN links FALSE-SHARING-AUDIT.md")
    fail_collect(fails, "(THREADPOOL-DESIGN.md)" in audit,
                 "FALSE-SHARING-AUDIT links THREADPOOL-DESIGN.md")
    for needle in ("repr(Rust)", "12.5%", "25%", "28,672"):
        fail_collect(fails, needle in audit,
                     f"FALSE-SHARING-AUDIT carries {needle!r}")
    for needle in ("THREADPOOL-DESIGN.md", "FALSE-SHARING-AUDIT.md",
                   "handoff-commandcode-2026-12-27.md"):
        fail_collect(fails, needle in index,
                     f"docs/INDEX.md links {needle}")
    fail_collect(
        fails,
        (ROOT / "archive" / "handoffs" / "handoff-commandcode-2026-12-27.md").is_file(),
        "archive/handoffs/handoff-commandcode-2026-12-27.md exists")

    # --- engine-threaded2 Pool (FS-1..FS-3) ---
    for needle in THREADED2_NEEDLES:
        fail_collect(fails, needle in t2,
                     f"engine-threaded2 needle: {needle[:48]!r}")
    fail_collect(fails, "repr(" not in t2,
                 "engine-threaded2 has no repr(...) (FS-1 caveat holds)")
    offs = pool_offsets(t2)
    fail_collect(fails, offs is not None,
                 "Pool fields parsed in source order (FS-1 table)")
    if offs is not None:
        for name, (lo, hi) in DOC_OFFSETS.items():
            got = (offs.get(name), offs.get(name, -1) + 8)
            fail_collect(fails, got == (lo, hi),
                         f"Pool offset {name} {got} == doc {lo}..{hi}")
        gen, done = offs["generation"], offs["done"]
        fail_collect(fails, done - gen == LINE,
                     f"generation/done {gen}/{done} are one line apart")
        for s in (f"{offs['generation']}..{offs['generation'] + 8}",
                  f"{offs['done']}..{offs['done'] + 8}"):
            fail_collect(fails, s in audit,
                         f"FALSE-SHARING-AUDIT offset {s} matches Pool")

    # --- v19 kernels + buffers (design table, FS-4..FS-9) ---
    for needle in V19_KERNELS:
        fail_collect(fails, needle in v19,
                     f"v19 kernel: {needle}")
    for needle in V19_BUFFER_NEEDLES:
        fail_collect(fails, needle in v19,
                     f"v19 buffer needle: {needle[:52]!r}")

    # --- exact line arithmetic ---
    fail_collect(fails, lines(0, 512) == 8 and lines(16, 512) == 9,
                 "512 B vector: 8 lines aligned / 9 misaligned")
    fail_collect(fails, lines(0, 256) == 4 and lines(16, 256) == 5,
                 "256 B vector: 4 lines aligned / 5 misaligned")
    for off in (0, 16, 32, 48):
        fail_collect(fails, lines(off, 512) in (8, 9)
                     and lines(off, 512) == (8 if off == 0 else 9),
                     f"512 B vector at base%64={off} lines exact")
    q4_group, q6_group = 64 * 4, 32 * 4
    fail_collect(fails, q4_group % LINE == 0 and q6_group % LINE == 0,
                 "decode group bytes 256/128 are 64 B multiples")
    for t in (32, 64, 128):
        row = t * 4
        ok = all(x % LINE == 0 for x in
                 (row, 4 * row, 8 * row, 32 * row, 64 * row))
        fail_collect(fails, ok,
                     f"prefill t_count={t}: row/tile/group strides 64 B mult")
    d, nkv, layers = 128, 8, 28
    ok = all(x % LINE == 0 for x in
             (d * 4, d * 2, nkv * d * 4, nkv * d * 2))
    fail_collect(fails, ok, "KV position/head/layer slices (d=128) 64 B mult")
    kbytes = layers * nkv * d * 8  # K+V f32 per token
    k16 = layers * nkv * d * 4     # K+V f16 per token
    vectors = 2 * layers * nkv
    extra = vectors * LINE  # one extra line per vector when misaligned
    fail_collect(fails, kbytes == 229376 and k16 == 114688 and vectors == 448,
                 "Qwen3-0.6B KV bytes/token 229376 f32 / 114688 f16")
    fail_collect(fails, extra * 8 == kbytes and extra * 4 == k16,
                 f"misaligned extra {extra} B = 12.5% f32 / 25% f16")
    for blocks in (1, 4, 16):
        ok = all(x % LINE == 0 for x in
                 (blocks * 256 * 32, blocks * 8 * 64, blocks * 64 * 4,
                  blocks * 16 * 32, blocks * 32 * 4))
        fail_collect(fails, ok,
                     f"load-thread group bytes (blocks={blocks}) 64 B mult")

    print("ALL PASS" if not fails else f"{len(fails)} FAILURES")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
