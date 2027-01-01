#!/usr/bin/env python3
"""s780: engine-v20-residue -> sink-f16 KL spike candidate.
Adds --kv q8sim|q8sink4|q8sink1|q4sim|q4sink4|q4sink1
(simulated block-32 quantize-dequantize on KV write, sink
positions f16 round-trip; storage stays f32) + full-logits
--score dump pos16..47 and 256..287 (s639 shape).
Anchor-asserted; shipped engine untouched."""
import pathlib
HERE = pathlib.Path(__file__).parent
s = (HERE.parent / "engine-v20-residue/engine.rt").read_text()

def rep(old, new, n=1):
    global s
    assert s.count(old) == n, (s.count(old), old[:80])
    s = s.replace(old, new)

# 1. sink_sim helper before qk_norm_rope_kv
rep("/// Fused QK-norm + RoPE + KV append",
    """/// s780 spike: simulated KV quant on write. mode 1..6 =
/// q8all,q8sink4,q8sink1,q4all,q4sink4,q4sink1. Block-32
/// symmetric quantize-dequantize per kv-head K and V;
/// sink positions (pos < 4 or < 1) f16 round-trip instead.
fn sink_sim(kcache: &mut [f32], vcache: &mut [f32],
            li: usize, nkv: usize, cap: usize, pos: usize,
            d: usize, mode: usize) {
    let levels = if mode <= 3 { 127.0f32 } else { 7.0f32 };
    let sink_n = if mode % 3 == 1 { 0usize }
                 else if mode % 3 == 2 { 4usize } else { 1usize };
    let mut j = 0;
    while j < nkv {
        let base = ((li * nkv + j) * cap + pos) * d;
        let mut which = 0;
        while which < 2 {
            let mut b = 0;
            while b < d {
                let end = if b + 32 < d { b + 32 } else { d };
                if pos < sink_n {
                    let mut i = b;
                    while i < end {
                        if which == 0 {
                            kcache[base + i] =
                                f16_to_f32(f32_to_f16(kcache[base + i]));
                        } else {
                            vcache[base + i] =
                                f16_to_f32(f32_to_f16(vcache[base + i]));
                        }
                        i += 1;
                    }
                } else {
                    let mut mx = 0.0f32;
                    let mut i = b;
                    while i < end {
                        let x = if which == 0 { kcache[base + i] }
                                else { vcache[base + i] };
                        let ax = if x < 0.0 { -x } else { x };
                        if ax > mx { mx = ax; }
                        i += 1;
                    }
                    let scale = mx / levels;
                    if scale > 0.0 {
                        i = b;
                        while i < end {
                            if which == 0 {
                                kcache[base + i] = (nearest_int(
                                    kcache[base + i] / scale) as f32)
                                    * scale;
                            } else {
                                vcache[base + i] = (nearest_int(
                                    vcache[base + i] / scale) as f32)
                                    * scale;
                            }
                            i += 1;
                        }
                    }
                }
                b = end;
            }
            which += 1;
        }
        j += 1;
    }
}

/// Fused QK-norm + RoPE + KV append""")

# 2. thread sink_mode through signature + both call sites
rep("                   vcache16: &mut [u16], kv_f16: bool,\n"
    "                   li: usize, cap: usize) {",
    "                   vcache16: &mut [u16], kv_f16: bool,\n"
    "                   li: usize, cap: usize, sink_mode: usize) {")
rep("kv_f16, li, cap);", "kv_f16, li, cap, sink_mode);", n=2)

# 3. apply sim after KV write: d!=128 early-return path + d==128 tail
rep("        return;\n    }\n    let half = 64usize;",
    "        if sink_mode != 0 && !kv_f16 {\n"
    "            sink_sim(kcache, vcache, li, nkv, cap, pos, d,\n"
    "                     sink_mode);\n"
    "        }\n"
    "        return;\n    }\n    let half = 64usize;")
rep("""        j += 1;
    }
}

// ---------- engine-v5 decode non-matvec kernels""",
    """        j += 1;
    }
    if sink_mode != 0 && !kv_f16 {
        sink_sim(kcache, vcache, li, nkv, cap, pos, d, sink_mode);
    }
}

// ---------- engine-v5 decode non-matvec kernels""")

# 4. main: sink_mode state + --kv sim values
rep("    let mut kv_auto = false; // s314: --kv auto, T=4096\n",
    "    let mut kv_auto = false; // s314: --kv auto, T=4096\n"
    "    let mut sink_mode: usize = 0; // s780 spike sim arms\n")
rep("""                } else if val == "auto" {
                    kv_auto = true;""",
    """                } else if val == "auto" {
                    kv_auto = true;
                } else if val == "q8sim" || val == "q8sink4"
                    || val == "q8sink1" || val == "q4sim"
                    || val == "q4sink4" || val == "q4sink1" {
                    kv_f16 = false;
                    kv_auto = false;
                    sink_mode = if val == "q8sim" { 1 }
                        else if val == "q8sink4" { 2 }
                        else if val == "q8sink1" { 3 }
                        else if val == "q4sim" { 4 }
                        else if val == "q4sink4" { 5 } else { 6 };""")

# 5. full-logits dump in --score (s639 shape, two strata)
anchor = """                println!("score pos={} tok={} target={} nll={:.6} top1={}",
                         pos, tok_id, target, nll, am);
"""
fmt16 = " ".join(["{:.6}"] * 16)
args16 = ", ".join(f"logits[base + {i}]" for i in range(16))
dump = anchor + f"""                // s780 KL dump: pos16..47 and 256..287.
                if (pos >= 16 && pos <= 47)
                    || (pos >= 256 && pos <= 287) {{
                    println!("klpos pos={{}} vocab={{}}", pos, vocab);
                    let mut base = 0;
                    while base + 16 <= vocab {{
                        println!("L {{}} {{}} {fmt16}",
                                 pos, base, {args16});
                        base += 16;
                    }}
                    while base < vocab {{
                        println!("L1 {{}} {{}} {{:.6}}", pos, base,
                                 logits[base]);
                        base += 1;
                    }}
                }}
"""
rep(anchor, dump)
(HERE / "engine.rt").write_text(s)
print("wrote engine.rt")
