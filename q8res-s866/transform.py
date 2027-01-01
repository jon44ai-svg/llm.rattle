#!/usr/bin/env python3
"""s866: engine-v20-residue -> KL dump + KV-quant emulation candidate.
Anchor-asserted; shipped engine untouched. --kvq modes emulate
dequantized values in the f32 cache (score mode is per-token):
1 q8, 2/3/4 q8+residual8/16/32, 5 per-channel-K group32 + V q8,
6 per-channel-K group32 + V residual32. Dump logits pos1984..2047."""
import pathlib
HERE = pathlib.Path(__file__).parent
s = (HERE.parent / "engine-v20-residue/engine.rt").read_text()

def sub(anchor, repl):
    global s
    assert s.count(anchor) == 1, (s.count(anchor), anchor[:80])
    s = s.replace(anchor, repl)

# 1. helpers after f32_to_f16 (anchor: its closing + next doc line)
sub("""    sign | half as u16
}
""", """    sign | half as u16
}

// ---- s866 spike helpers (candidate only) ----
fn s866_round_q(x: f32, scale: f32) -> f32 {
    let y = x / scale;
    let q = if y >= 0.0 { (y + 0.5) as i32 } else { (y - 0.5) as i32 };
    let qc = if q > 127 { 127 } else if q < -127 { -127 } else { q };
    (qc as f32) * scale
}
fn s866_q8_block(cache: &mut [f32], base: usize) {
    let mut mx = 0.0f32;
    let mut i = 0;
    while i < 32 {
        let a = cache[base + i];
        let av = if a < 0.0 { -a } else { a };
        if av > mx { mx = av; }
        i += 1;
    }
    if mx == 0.0 { return; }
    let scale = f16_to_f32(f32_to_f16(mx / 127.0));
    i = 0;
    while i < 32 {
        cache[base + i] = s866_round_q(cache[base + i], scale);
        i += 1;
    }
}
fn s866_token(cache: &mut [f32], li: usize, nkv: usize,
              cap: usize, d: usize, tok: usize, q8: bool) {
    let mut j = 0;
    while j < nkv {
        let base = ((li * nkv + j) * cap + tok) * d;
        if q8 {
            let mut b = 0;
            while b < d { s866_q8_block(cache, base + b); b += 32; }
        } else {
            let mut i = 0;
            while i < d {
                cache[base + i] = f16_to_f32(f32_to_f16(cache[base + i]));
                i += 1;
            }
        }
        j += 1;
    }
}
fn s866_pck_group(kc: &mut [f32], li: usize, nkv: usize,
                  cap: usize, d: usize, start: usize) {
    let mut j = 0;
    while j < nkv {
        let head = (li * nkv + j) * cap;
        let mut c = 0;
        while c < d {
            let mut mx = 0.0f32;
            let mut t = 0;
            while t < 32 {
                let a = kc[(head + start + t) * d + c];
                let av = if a < 0.0 { -a } else { a };
                if av > mx { mx = av; }
                t += 1;
            }
            if mx > 0.0 {
                let scale = f16_to_f32(f32_to_f16(mx / 127.0));
                t = 0;
                while t < 32 {
                    let at = (head + start + t) * d + c;
                    kc[at] = s866_round_q(kc[at], scale);
                    t += 1;
                }
            }
            c += 1;
        }
        j += 1;
    }
}
fn s866_hook(mode: usize, kc: &mut [f32], vc: &mut [f32],
             li: usize, nkv: usize, cap: usize, d: usize,
             pos: usize) {
    if mode == 0 || d != 128 { return; }
    if mode == 1 {
        s866_token(kc, li, nkv, cap, d, pos, true);
        s866_token(vc, li, nkv, cap, d, pos, true);
    } else if mode >= 2 && mode <= 4 {
        let w = if mode == 2 { 8 } else if mode == 3 { 16 } else { 32 };
        s866_token(kc, li, nkv, cap, d, pos, false);
        s866_token(vc, li, nkv, cap, d, pos, false);
        if pos >= w {
            s866_token(kc, li, nkv, cap, d, pos - w, true);
            s866_token(vc, li, nkv, cap, d, pos - w, true);
        }
    } else {
        // 5/6: per-channel K group32, current group stays f16
        s866_token(kc, li, nkv, cap, d, pos, false);
        if pos > 0 && pos % 32 == 0 {
            s866_pck_group(kc, li, nkv, cap, d, pos - 32);
        }
        if mode == 5 {
            s866_token(vc, li, nkv, cap, d, pos, true);
        } else {
            s866_token(vc, li, nkv, cap, d, pos, false);
            if pos >= 32 {
                s866_token(vc, li, nkv, cap, d, pos - 32, true);
            }
        }
    }
}
""")

# 2. --kvq arg
sub("    let mut kv_auto = false; // s314: --kv auto, T=4096\n",
    "    let mut kv_auto = false; // s314: --kv auto, T=4096\n"
    "    let mut kvq_mode: usize = 0; // s866 spike\n")
sub('|| arg == "--load-threads" || arg == "--kv"',
    '|| arg == "--load-threads" || arg == "--kv" || arg == "--kvq"')
sub("""            } else if arg == "--vnni" {""",
    """            } else if arg == "--kvq" {
                kvq_mode = match parse_usize(&val) {
                    Some(n) if n <= 6 => n,
                    _ => fail(format!("bad --kvq \\"{}\\" (0..6)", val)),
                };
            } else if arg == "--vnni" {""")

# 3. hook after decode KV append
sub("""                            kv_f16, li, cap);
            let mut j = 0; // scalar-attn fallback below reuses j
""", """                            kv_f16, li, cap);
            s866_hook(kvq_mode, &mut kcache32, &mut vcache32,
                      li, nkv, cap, d, pos);
            let mut j = 0; // scalar-attn fallback below reuses j
""")

# 4. full-logits dump pos1984..2047 (s639 shape)
anchor = """                println!("score pos={} tok={} target={} nll={:.6} top1={}",
                         pos, tok_id, target, nll, am);
"""
fmt16 = " ".join(["{:.6}"] * 16)
args16 = ", ".join(f"logits[base + {i}]" for i in range(16))
sub(anchor, anchor + f"""                if pos >= 1984 && pos <= 2047 {{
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
""")
(HERE / "engine.rt").write_text(s)
print("wrote engine.rt", len(s))
