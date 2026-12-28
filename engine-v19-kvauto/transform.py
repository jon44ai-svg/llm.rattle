#!/usr/bin/env python3
"""s314: shapepolicy + opt-in --kv auto (s301 option B).

`--kv auto` resolves f16 iff cap >= 4096 (cap = prompt_len
+ gen_count; score sets gen_count=1 first), resolved once
after cap is computed and before KV allocation; no mid-run
conversion. Default unchanged (f32); explicit f32/f16
unchanged; last --kv flag wins. Banner prints resolved
kv= first, then kv_auto=cap<N>>=T4096 / cap<N><T4096 /
off, so existing parsers keep working. Resolution only
sets the existing kv_f16 bool: no new numerics, auto
below T == f32 bit-identical, at/above T == f16 exact.
"""
import hashlib, os
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "archive", "engine-v19-shapepolicy", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")
def sub(s, old, new, what):
    assert s.count(old) == 1, (what, s.count(old)); return s.replace(old, new)
def main():
    src = open(SRC).read(); base = hashlib.sha256(src.encode()).hexdigest()
    usage = "[--attn simd|w|exact] [--kv f32|f16] [--debug] [--score]"
    assert src.count(usage) == 2, ("usage", src.count(usage))
    src = src.replace(usage, usage.replace("f32|f16]", "f32|f16|auto]"))
    src = sub(src, "    let mut kv_f16 = false; // s234: --kv f16",
              "    let mut kv_f16 = false; // s234: --kv f16\n"
              "    let mut kv_auto = false; // s314: --kv auto, T=4096",
              "decl")
    src = sub(src, """            } else if arg == "--kv" {
                if val == "f32" {
                    kv_f16 = false;
                } else if val == "f16" {
                    kv_f16 = true;
                } else {
                    fail(format!("bad --kv \\"{}\\" (f32|f16)",
                                 val));
                }""",
              """            } else if arg == "--kv" {
                if val == "f32" {
                    kv_f16 = false;
                    kv_auto = false;
                } else if val == "f16" {
                    kv_f16 = true;
                    kv_auto = false;
                } else if val == "auto" {
                    kv_auto = true;
                } else {
                    fail(format!("bad --kv \\"{}\\" (f32|f16|auto)",
                                 val));
                }""", "parse")
    src = sub(src, """    if score { gen_count = 1; }
    let cap = prompt.len() + gen_count;""",
              """    if score { gen_count = 1; }
    let cap = prompt.len() + gen_count;
    // s314: --kv auto resolves once, before allocation.
    if kv_auto {
        kv_f16 = cap >= 4096;
    }""", "resolve")
    src = sub(src, 'println!("v19-shapepolicy attn={} debug={} chunk={} '
                   'rope_table_bytes={} kv={} kv_bytes_token={}",',
              'println!("v19-kvauto attn={} debug={} chunk={} '
              'rope_table_bytes={} kv={} kv_auto={} kv_bytes_token={}",',
              "banner fmt")
    src = sub(src, """             if kv_f16 { "f16" } else { "f32" },""",
              """             if kv_f16 { "f16" } else { "f32" },
             if kv_auto {
                 if cap >= 4096 {
                     format!("cap{}>=T4096", cap)
                 } else {
                     format!("cap{}<T4096", cap)
                 }
             } else {
                 "off".to_string()
             },""", "banner arg")
    open(OUT, "w").write(src)
    print(f"kvauto: base {base[:12]} -> "
          f"{hashlib.sha256(src.encode()).hexdigest()[:12]}, "
          f"{src.count(chr(10))} lines")
if __name__ == "__main__":
    main()
