#!/usr/bin/env python3
"""Wave-2 gate for the s735 residency loader + s734 dispatch wiring.

Cases = README wave-2 hypotheses H8/H10-H13 (H9 is check.py):
split synthetic == single bitwise, sparse real-geometry 882 plan +
RSS bound, tiny-shelf eviction correctness, checkpoint/resume,
named split rejects, no foreign-C TU. Builds nothing; run
./build.sh first. No real Qwen4 file, no forward on sparse real
geometry, no speed claim (timings [VM Xeon-8321HC t1] + loadavg,
direction-only).
"""
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(HERE, "engine_qwen4")
sys.path.insert(0, HERE)
import gen_fixture  # noqa: E402

ALIGN = 32
BLOCK = {0: (1, 4), 8: (32, 34), 12: (256, 144), 20: (32, 18),
         30: (1, 2)}  # F32 Q8_0 Q4_K IQ4_NL BF16
TYPE_ID = {"F32": 0, "Q8_0": 8, "Q4_K": 12, "IQ4_NL": 20, "BF16": 30}
TMP = tempfile.mkdtemp(prefix="engine-qwen4-residency-")
FAIL = []


def check(label, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + label +
          (f"  {detail}" if detail else ""))
    if not cond:
        FAIL.append(label)


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def run_rss(cmd):
    """Run cmd, return (rc, stdout, stderr, child maxrss KiB, wall)."""
    out_path = os.path.join(TMP, "rss-out.txt")
    err_path = os.path.join(TMP, "rss-err.txt")
    t0 = time.time()
    with open(out_path, "wb") as out, open(err_path, "wb") as err:
        proc = subprocess.Popen(cmd, stdout=out, stderr=err)
        _, status, ru = os.wait4(proc.pid, 0)
    wall = time.time() - t0
    rc = os.waitstatus_to_exitcode(status)
    with open(out_path) as f:
        stdout = f.read()
    with open(err_path) as f:
        stderr = f.read()
    return rc, stdout, stderr, ru.ru_maxrss, wall


def write_gguf(path, meta, tensors, sparse=False):
    """meta: [(key, encoded value bytes incl. type id)];
    tensors: [(name, dims, type_id, data bytes | None-if-sparse)]."""
    infos, spans, offset = b"", [], 0
    for name, dims, tid, data in tensors:
        elems = 1
        for d in dims:
            elems *= d
        be, bb = BLOCK[tid]
        size = elems // be * bb
        if data is not None:
            assert len(data) == size, (name, len(data), size)
        spans.append((offset, size, data))
        infos += (gen_fixture.s(name)
                  + struct.pack("<I", len(dims))
                  + b"".join(struct.pack("<Q", d) for d in dims)
                  + struct.pack("<IQ", tid, offset))
        offset = (offset + size + ALIGN - 1) // ALIGN * ALIGN
    header = (b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))
              + b"".join(gen_fixture.s(k) + v for k, v in meta) + infos)
    data_start = (len(header) + ALIGN - 1) // ALIGN * ALIGN
    with open(path, "wb") as f:
        f.write(header + b"\x00" * (data_start - len(header)))
        if sparse:
            f.truncate(data_start + offset)
        else:
            for off, size, data in spans:
                f.seek(data_start + off)
                f.write(data if data is not None else b"\x00" * size)
    return path


def split_meta(no, count, total, full=None, arch=True):
    meta = list(full) if full else []
    if arch and not full:
        meta.append(("general.architecture",
                     gen_fixture.kv_str("qwen4exp")))
    # Real ggml-org split metadata types: u16/u16/i32 (RunPod Paris
    # 2026-12-31 candidate split-mismatch root cause; u32-only
    # fixtures masked it).
    meta += [("split.count", gen_fixture.kv_u16(count)),
             ("split.no", gen_fixture.kv_u16(no)),
             ("split.tensors.count", gen_fixture.kv_i32(total))]
    return meta


def synthetic_split(directory, total_delta=0, dup=False, bad_no=False):
    """Main synthetic fixture re-emitted as a 3-shard split set."""
    m = gen_fixture.s115.Model(
        dict(hc_low_rank=32, ple_heads_per=1, ple_head_dim=32))
    c = m.c
    full = gen_fixture.metadata(c, m)
    spec = gen_fixture.tensor_specs(c, m)
    shards = [[], [], []]
    for i, (name, dims, tid, w) in enumerate(spec):
        if dup and i == 1:
            name = "token_embd.weight"  # collides with shard 0
        shards[i % 3].append(
            (name, dims, tid, gen_fixture.QUANT[tid](w)))
    paths = []
    for no in range(3):
        p = os.path.join(directory,
                         f"synth-{no + 1:05d}-of-00003.gguf")
        meta = split_meta(
            3 if (bad_no and no == 2) else no, 3,
            len(spec) + total_delta,
            full=full if no == 0 else None,
            arch=(no != 2))  # shard 2 omits arch: relaxed path
        write_gguf(p, meta, shards[no])
        paths.append(p)
    return paths, len(spec)


def shelf_stats(stderr):
    lines = [ln for ln in stderr.splitlines()
             if ln.startswith("shelf cap_bytes=")]
    assert lines, f"no shelf stats in stderr:\n{stderr}"
    return {k: float(v) if "." in v else int(v)
            for k, v in re.findall(r"(\w+)=([\d.]+)", lines[-1])}


def plan_map(text):
    out = {}
    for ln in text.splitlines():
        m = re.match(r"plan (\w+) tensors=(\d+) bytes=(\d+)", ln)
        if m:
            out[m.group(1)] = (int(m.group(2)), int(m.group(3)))
    return out


def encode_meta_value(key, v):
    """s681 fixture.json metadata value -> GGUF kv value bytes."""
    U32, F32_M, BOOL, STR, ARR, U64 = 4, 6, 7, 8, 9, 10
    if isinstance(v, bool):
        return struct.pack("<IB", BOOL, 1 if v else 0)
    if isinstance(v, str):
        return gen_fixture.kv_str(v)
    if isinstance(v, float):
        return gen_fixture.kv_f32(v)
    if isinstance(v, int):
        return gen_fixture.kv_u32(v)
    if isinstance(v, list):
        if v and isinstance(v[0], str):
            return gen_fixture.kv_arr(STR, v)
        if v and isinstance(v[0], bool):
            return (struct.pack("<IIQ", ARR, BOOL, len(v))
                    + bytes(1 if x else 0 for x in v))
        if key in ("qwen4exp.ple.layer_multipliers",
                   "qwen4exp.ple.head_offsets",
                   "qwen4exp.ple.head_vocab_sizes"):
            return gen_fixture.kv_arr(U64, v)
        return gen_fixture.kv_arr(U32, v)
    raise AssertionError((key, v))


def sparse_real_plan():
    """H10: 882-tensor real inventory, 3 sparse shards, --plan."""
    fixture = json.load(open(os.path.join(
        HERE, "..", "later-qwen-fences-s680-s681", "fixture.json")))
    model = [m for m in fixture["models"]
             if m["label"].startswith("qwen4")][0]
    tensors = model["tensors"]
    assert len(tensors) == 882
    full = [(k, encode_meta_value(k, v))
            for k, v in model["metadata"].items()
            if not k.startswith("split.")]
    shards = [[], [], []]
    for i, t in enumerate(tensors):
        shards[i % 3].append(
            (t["name"], t["dims"], TYPE_ID[t["type"]], None))
    paths = []
    for no in range(3):
        p = os.path.join(TMP, f"real-{no + 1:05d}-of-00003.gguf")
        write_gguf(p, split_meta(no, 3, 882,
                                 full=full if no == 0 else None),
                   shards[no], sparse=True)
        paths.append(p)
    rc, out, err, rss_kib, wall = run_rss(
        [ENGINE, paths[0], "--plan"])
    plan = plan_map(out)
    # C1 (s739): output head resident, not streamed.
    expect = {"resident": (760, 2166493696 + 540344320),
              "shelf": (120, 18119393280),
              "gather": (2, 12060602368),
              "stream": (0, 0)}
    check("H10 sparse real-geometry --plan accepts, plan exact",
          rc == 0 and plan == expect
          and "plan shards=3 tensors=882" in out
          and "step " not in out and "config " not in out,
          f"rc={rc} plan={plan} err={err.strip()[:200]}")
    check("H10 plan RSS < 256 MiB bound (headers only, no load)",
          rss_kib < 256 * 1024,
          f"maxrss={rss_kib / 1024:.1f} MiB wall={wall:.2f}s "
          f"[VM Xeon-8321HC t1] loadavg={os.getloadavg()}")
    return paths[0]


def main():
    assert os.path.exists(ENGINE), "run ./build.sh first"
    print(f"fixtures in {TMP} loadavg={os.getloadavg()}")

    sparse_real_plan()  # H10 first: clean child-RSS measurement

    # Single-file reference + split set (H8).
    data, _ = gen_fixture.build()
    single = os.path.join(TMP, "single.gguf")
    with open(single, "wb") as f:
        f.write(data)
    paths, n_tensors = synthetic_split(TMP)
    prompt, gen = "2,10,20,30", "20"
    ref = run([ENGINE, single, prompt, gen])
    assert ref.returncode == 0, ref.stderr
    split = run([ENGINE, paths[0], prompt, gen])
    check("H8 split synthetic == single bitwise (stdout)",
          split.returncode == 0 and split.stdout == ref.stdout,
          f"rc={split.returncode} err={split.stderr.strip()[:200]}")
    plan = plan_map(split.stderr)
    check("H8 residency plan printed (stderr), classes sum to tensors",
          sum(v[0] for v in plan.values()) == n_tensors
          and plan.get("gather", (0,))[0] == 2
          and plan.get("stream", (0,))[0] == 0  # C1: head resident
          and plan.get("shelf", (0,))[0] == 12,
          f"plan={plan} tensors={n_tensors}")
    pre = run([ENGINE, paths[0], prompt, gen, "--prefill"])
    check("H8 split --prefill == decode bitwise",
          pre.returncode == 0 and pre.stdout == ref.stdout)
    plan_only = run([ENGINE, paths[0], "--plan"])
    check("H8 --plan on synthetic split: plan only, no forward",
          plan_only.returncode == 0
          and plan_map(plan_only.stdout) == plan
          and "step " not in plan_only.stdout)

    # Shelf stats + tiny-cache eviction (H11).
    stats = shelf_stats(split.stderr)
    check("H11 default shelf: hits>0, evictions=0, MB stats printed",
          stats["hits"] > 0 and stats["evictions"] == 0
          and stats["misses"] > 0 and stats["miss_mb"] > 0,
          f"{stats}")
    tiny = run([ENGINE, paths[0], prompt, gen,
                "--shelf-bytes", "4096"])
    tstats = shelf_stats(tiny.stderr)
    check("H11 tiny shelf (4096 B) evicts, stdout bitwise unchanged",
          tiny.returncode == 0 and tiny.stdout == ref.stdout
          and tstats["evictions"] > 0 and tstats["misses"] > 0
          and tstats["peak_bytes"] <= 4096 + 3 * 2304,
          f"{tstats}")
    zero = run([ENGINE, paths[0], prompt, gen, "--shelf-bytes", "0"])
    check("H11 zero-cap shelf still correct (pinned working set)",
          zero.returncode == 0 and zero.stdout == ref.stdout,
          f"{shelf_stats(zero.stderr)}")

    # Checkpoint / resume / heartbeat (H12).
    ck = os.path.join(TMP, "ckpt.bin")
    stop = run([ENGINE, paths[0], prompt, gen, "--checkpoint", ck,
                "--stop-after-emits", "7", "--heartbeat"])
    check("H12 stop-after-emits 7: partial stdout, heartbeat lines",
          stop.returncode == 0 and "gen " not in stop.stdout
          and stop.stdout.count("step ") == 7
          and "heartbeat emit" in stop.stderr
          and "heartbeat resident done" in stop.stderr,
          f"rc={stop.returncode} err={stop.stderr.strip()[-200:]}")
    resume = run([ENGINE, paths[0], prompt, gen, "--resume", ck])
    def lines(out, prefixes):
        return [ln for ln in out.splitlines()
                if ln.split(" ", 1)[0] in prefixes]
    check("H12 resume == uninterrupted (step/vals/gen/checksum)",
          resume.returncode == 0
          and lines(stop.stdout, ("step", "vals"))
          + lines(resume.stdout, ("step", "vals"))
          == lines(ref.stdout, ("step", "vals"))
          and lines(resume.stdout, ("gen", "checksum", "done"))
          == lines(ref.stdout, ("gen", "checksum", "done")),
          f"rc={resume.returncode} err={resume.stderr.strip()[:200]}")
    bad = run([ENGINE, paths[0], "2,10,20,31", gen, "--resume", ck])
    check("H12 resume wrong prompt rejects checkpoint-mismatch",
          bad.returncode != 0
          and "checkpoint-mismatch" in bad.stderr
          and "gen " not in bad.stdout,
          f"rc={bad.returncode} err={bad.stderr.strip()[:160]}")

    # Tied head: output.weight absent, head streams token_embd
    # (gather class as matrix). Untied fixture output is a byte-
    # identical Q8_0 copy of the embedding, so stdout must match.
    m = gen_fixture.s115.Model(
        dict(hc_low_rank=32, ple_heads_per=1, ple_head_dim=32))
    spec = [t for t in gen_fixture.tensor_specs(m.c, m)
            if t[0] != "output.weight"]
    tied = os.path.join(TMP, "tied.gguf")
    write_gguf(tied, gen_fixture.metadata(m.c, m),
               [(n, d, tid, gen_fixture.QUANT[tid](w))
                for n, d, tid, w in spec])
    r = run([ENGINE, tied, prompt, gen])
    check("H8 tied head (gather-class stream) == untied bitwise "
          "(modulo config tied= field)",
          r.returncode == 0
          and "tied=true" in r.stdout
          and lines(r.stdout, ("step", "vals", "gen", "checksum"))
          == lines(ref.stdout, ("step", "vals", "gen", "checksum")),
          f"rc={r.returncode} err={r.stderr.strip()[:160]}")

    # Resume from a completed checkpoint + corrupt checkpoint.
    ck2 = os.path.join(TMP, "ckpt-done.bin")
    full = run([ENGINE, paths[0], prompt, gen, "--checkpoint", ck2])
    again = run([ENGINE, paths[0], prompt, gen, "--resume", ck2])
    check("H12 resume from completed checkpoint reprints gen/checksum",
          full.returncode == 0 and again.returncode == 0
          and lines(again.stdout, ("gen", "checksum", "done"))
          == lines(ref.stdout, ("gen", "checksum", "done"))
          and "step " not in again.stdout)
    with open(ck2, "r+b") as f:
        f.truncate(64)
    r = run([ENGINE, paths[0], prompt, gen, "--resume", ck2])
    check("H12 truncated checkpoint rejects checkpoint-corrupt",
          r.returncode != 0 and "checkpoint-corrupt" in r.stderr
          and "gen " not in r.stdout, r.stderr.strip()[-160:])

    # Named split rejects (H13).
    lone_dir = os.path.join(TMP, "lone")
    os.makedirs(lone_dir)
    lone_paths, _ = synthetic_split(lone_dir)
    os.remove(lone_paths[1])
    r = run([ENGINE, lone_paths[0], prompt, "4"])
    check("H13 missing sibling rejects missing-shard, no tokens",
          r.returncode != 0 and "missing-shard" in r.stderr
          and "gen " not in r.stdout, r.stderr.strip()[:160])
    inc_dir = os.path.join(TMP, "incomplete")
    os.makedirs(inc_dir)
    inc_paths, _ = synthetic_split(inc_dir, total_delta=1)
    r = run([ENGINE, inc_paths[0], prompt, "4"])
    check("H13 declared tensors.count>present rejects incomplete-split",
          r.returncode != 0 and "incomplete-split" in r.stderr
          and "gen " not in r.stdout, r.stderr.strip()[:160])
    gap_dir = os.path.join(TMP, "gap")
    os.makedirs(gap_dir)
    gap_paths, _ = synthetic_split(gap_dir, bad_no=True)
    r = run([ENGINE, gap_paths[0], prompt, "4"])
    check("H13 split.no gap rejects incomplete-split",
          r.returncode != 0 and "incomplete-split" in r.stderr
          and "gen " not in r.stdout, r.stderr.strip()[:160])
    dup_dir = os.path.join(TMP, "dup")
    os.makedirs(dup_dir)
    dup_paths, _ = synthetic_split(dup_dir, dup=True)
    r = run([ENGINE, dup_paths[0], prompt, "4"])
    check("H13 duplicate tensor rejects duplicate-tensor",
          r.returncode != 0 and "duplicate-tensor" in r.stderr
          and "gen " not in r.stdout, r.stderr.strip()[:160])
    build_sh = open(os.path.join(HERE, "build.sh")).read()
    check("H13 no foreign-C kernels-qwen4 TU linked (Rattle-native)",
          "kernels-qwen4" not in build_sh and "kq4" not in build_sh)

    print(f"\n{'ALL PASS' if not FAIL else 'FAILURES: ' + str(FAIL)}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
