#!/usr/bin/env python3
"""s714 phase micro generator: extract shipped attn_decode_pair +
attn_prefill_pair + guard_denom verbatim from engine-v20-residue,
emit uninstrumented control + timer-instrumented copies (phase
accumulators only; no arithmetic/order/layout change).
Anchors asserted with exact counts; any drift fails the build."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "engine-v20-residue", "engine.rt")
text = open(SRC).read()


def extract(name):
    start = text.index(f"fn {name}(")
    brace = text.index("{", start)
    depth = 0
    for i in range(brace, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    raise AssertionError(name)


def sub_once(body, old, new, label):
    assert body.count(old) == 1, (label, body.count(old))
    return body.replace(old, new)


guard = extract("guard_denom")
guard = sub_once(guard,
                 'fail(format!("guard: softmax denom not positive finite"));',
                 'println!("guard: bad denom");', "guard fail")

decode = extract("attn_decode_pair")
prefill = extract("attn_prefill_pair")

# --- instrumented decode: phases dot(+q load) / exp+denom / V ---
dprof = decode.replace("fn attn_decode_pair(", "fn attn_decode_pair_prof(", 1)
dprof = sub_once(dprof, "scalar_dot: bool) {",
                 "scalar_dot: bool, timers: &mut [u128]) {", "d sig")
dprof = sub_once(dprof, "        let rb = qb + d;\n",
                 "        let rb = qb + d;\n"
                 "        let ph = Instant::now();\n", "d ph0")
dprof = sub_once(dprof, "        let mut denom = 0.0f32;\n",
                 "        timers[0] += ph.elapsed().as_nanos();\n"
                 "        let ph = Instant::now();\n"
                 "        let mut denom = 0.0f32;\n", "d ph1")
dprof = sub_once(dprof, "        let mut o0 = Simd::<f32, 16>::splat(0.0);\n",
                 "        timers[1] += ph.elapsed().as_nanos();\n"
                 "        let ph = Instant::now();\n"
                 "        let mut o0 = Simd::<f32, 16>::splat(0.0);\n",
                 "d ph2")
dprof = sub_once(dprof, "        kv += 1;\n",
                 "        timers[2] += ph.elapsed().as_nanos();\n"
                 "        kv += 1;\n", "d ph3")

# --- instrumented prefill: phases dot(+q load) / exp+denom+div / V ---
pprof = prefill.replace("fn attn_prefill_pair(",
                        "fn attn_prefill_pair_prof(", 1)
pprof = sub_once(pprof, "scalar_dot: bool) {",
                 "scalar_dot: bool, timers: &mut [u128]) {", "p sig")
pprof = sub_once(pprof, "            let rb = qb + d;\n",
                 "            let rb = qb + d;\n"
                 "            let ph = Instant::now();\n", "p ph0")
pprof = sub_once(pprof, "            let mut denom = 0.0f32;\n",
                 "            timers[0] += ph.elapsed().as_nanos();\n"
                 "            let ph = Instant::now();\n"
                 "            let mut denom = 0.0f32;\n", "p ph1")
pprof = sub_once(pprof,
                 "            let mut o0 = Simd::<f32, 16>::splat(0.0);\n",
                 "            timers[1] += ph.elapsed().as_nanos();\n"
                 "            let ph = Instant::now();\n"
                 "            let mut o0 = Simd::<f32, 16>::splat(0.0);\n",
                 "p ph2")
pprof = sub_once(pprof, "            kv += 1;\n",
                 "            timers[2] += ph.elapsed().as_nanos();\n"
                 "            kv += 1;\n", "p ph3")

MAIN = r'''
fn fill(seed: &mut u64, buf: &mut [f32], lo: f32, span: f32) {
    let mut i = 0;
    while i < buf.len() {
        let s = (*seed).wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *seed = s;
        let u = ((s >> 40) as f32) / 16777216.0;
        buf[i] = lo + u * span;
        i += 1;
    }
}

fn checksum(buf: &[f32]) -> u64 {
    let mut h: u64 = 1469598103934665603;
    let mut i = 0;
    while i < buf.len() {
        h ^= buf[i].to_bits() as u64;
        h = h.wrapping_mul(1099511628211);
        i += 1;
    }
    h
}

fn median(v: &[f64]) -> f64 {
    let mut s: Vec<f64> = Vec::new();
    let mut i = 0;
    while i < v.len() { s.push(v[i]); i += 1; }
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[s.len() / 2]
}

fn main() {
    // Qwen3-0.6B shape: 28 layers, nq16 nkv8 d128 group2.
    // Decode unit: one token at pos191 (gen128 mean ctx~192),
    // all 28 layers (li rotates cache slab). Prefill unit:
    // chunk64 at chunk_start64 (pp128 second chunk, pos64..127),
    // 8 layer buffers rotated (cache footprint bounded).
    let scale = 1.0f32 / (128.0f32).sqrt();
    let mut seed: u64 = 0x5eed714;
    // decode buffers: cap256, 28 layers in one cache each
    let dcap = 256usize;
    let mut dk = vec![0.0f32; 28 * 8 * dcap * 128];
    let mut dv = vec![0.0f32; 28 * 8 * dcap * 128];
    fill(&mut seed, &mut dk, -1.5, 3.0);
    fill(&mut seed, &mut dv, -0.5, 1.0);
    let mut q = vec![0.0f32; 16 * 128];
    fill(&mut seed, &mut q, -1.5, 3.0);
    let mut attn = vec![0.0f32; 16 * 128];
    let mut attn_ref = vec![0.0f32; 16 * 128];
    let mut sc = vec![0.0f32; 512];
    let mut pr = vec![0.0f32; 512];
    let mut scb = vec![0.0f32; 512];
    let mut prb = vec![0.0f32; 512];
    // identity: prof vs control, decode
    let mut timers = [0u128; 3];
    let mut li = 0;
    while li < 28 {
        attn_decode_pair(&q, &dk, &dv, &mut attn_ref, li, 8, dcap,
                         191, scale, &mut sc, &mut pr, &mut scb,
                         &mut prb, false);
        attn_decode_pair_prof(&q, &dk, &dv, &mut attn, li, 8, dcap,
                              191, scale, &mut sc, &mut pr, &mut scb,
                              &mut prb, false, &mut timers);
        li += 1;
    }
    println!("identity decode bad_bits_checksum_eq={} sum={:016x}",
             checksum(&attn) == checksum(&attn_ref), checksum(&attn));
    // prefill buffers: cap128, 8 layers, chunk64 start64
    let pcap = 128usize;
    let mut pk = vec![0.0f32; 8 * 8 * pcap * 128];
    let mut pv = vec![0.0f32; 8 * 8 * pcap * 128];
    fill(&mut seed, &mut pk, -1.5, 3.0);
    fill(&mut seed, &mut pv, -0.5, 1.0);
    let mut qc = vec![0.0f32; 64 * 16 * 128];
    fill(&mut seed, &mut qc, -1.5, 3.0);
    let mut attnc = vec![0.0f32; 64 * 16 * 128];
    let mut attnc_ref = vec![0.0f32; 64 * 16 * 128];
    let mut ptimers = [0u128; 3];
    li = 0;
    while li < 8 {
        attn_prefill_pair(&qc, &pk, &pv, &mut attnc_ref, li, 16, 8,
                          pcap, 64, 64, scale, &mut sc, &mut pr,
                          &mut scb, &mut prb, false);
        attn_prefill_pair_prof(&qc, &pk, &pv, &mut attnc, li, 16, 8,
                               pcap, 64, 64, scale, &mut sc, &mut pr,
                               &mut scb, &mut prb, false, &mut ptimers);
        li += 1;
    }
    println!("identity prefill bad_bits_checksum_eq={} sum={:016x}",
             checksum(&attnc) == checksum(&attnc_ref),
             checksum(&attnc));
    // timed rounds, interleaved control/prof, round0 warmup
    let rounds = 13usize;
    let mut dctl: Vec<f64> = Vec::new();
    let mut dprof_ms: Vec<f64> = Vec::new();
    let mut dshare = [[0.0f64; 12]; 3];
    let mut pctl: Vec<f64> = Vec::new();
    let mut pprof_ms: Vec<f64> = Vec::new();
    let mut pshare = [[0.0f64; 12]; 3];
    let mut round = 0;
    while round < rounds {
        // decode control: 28 layers x 4 tokens
        let t0 = Instant::now();
        let mut rep = 0;
        while rep < 4 {
            li = 0;
            while li < 28 {
                attn_decode_pair(&q, &dk, &dv, &mut attn, li, 8,
                                 dcap, 191, scale, &mut sc, &mut pr,
                                 &mut scb, &mut prb, false);
                li += 1;
            }
            rep += 1;
        }
        let dctl_ms = t0.elapsed().as_nanos() as f64 / 1.0e6 / 4.0;
        // decode prof
        timers = [0u128; 3];
        let t0 = Instant::now();
        rep = 0;
        while rep < 4 {
            li = 0;
            while li < 28 {
                attn_decode_pair_prof(&q, &dk, &dv, &mut attn, li, 8,
                                      dcap, 191, scale, &mut sc,
                                      &mut pr, &mut scb, &mut prb,
                                      false, &mut timers);
                li += 1;
            }
            rep += 1;
        }
        let dprof_total = t0.elapsed().as_nanos() as f64 / 1.0e6 / 4.0;
        // prefill control: 8 layers chunk64
        let t0 = Instant::now();
        li = 0;
        while li < 8 {
            attn_prefill_pair(&qc, &pk, &pv, &mut attnc, li, 16, 8,
                              pcap, 64, 64, scale, &mut sc, &mut pr,
                              &mut scb, &mut prb, false);
            li += 1;
        }
        let pctl_ms = t0.elapsed().as_nanos() as f64 / 1.0e6;
        ptimers = [0u128; 3];
        let t0 = Instant::now();
        li = 0;
        while li < 8 {
            attn_prefill_pair_prof(&qc, &pk, &pv, &mut attnc, li, 16,
                                   8, pcap, 64, 64, scale, &mut sc,
                                   &mut pr, &mut scb, &mut prb, false,
                                   &mut ptimers);
            li += 1;
        }
        let pprof_total = t0.elapsed().as_nanos() as f64 / 1.0e6;
        if round > 0 {
            dctl.push(dctl_ms);
            dprof_ms.push(dprof_total);
            pctl.push(pctl_ms);
            pprof_ms.push(pprof_total);
            let dsum = (timers[0] + timers[1] + timers[2]) as f64;
            let psum = (ptimers[0] + ptimers[1] + ptimers[2]) as f64;
            let mut p = 0;
            while p < 3 {
                dshare[p][round - 1] = timers[p] as f64 / dsum * 100.0;
                pshare[p][round - 1] = ptimers[p] as f64 / psum * 100.0;
                p += 1;
            }
        }
        round += 1;
    }
    println!("decode ctx192 ctl_med_ms_per_token={:.4} prof_med_ms={:.4} prof_over_ctl={:.4}",
             median(&dctl), median(&dprof_ms),
             median(&dprof_ms) / median(&dctl));
    println!("decode phase shares % median dot={:.2} exp_denom={:.2} v={:.2}",
             median(&dshare[0]), median(&dshare[1]),
             median(&dshare[2]));
    println!("prefill chunk64x8layers ctl_med_ms={:.4} prof_med_ms={:.4} prof_over_ctl={:.4}",
             median(&pctl), median(&pprof_ms),
             median(&pprof_ms) / median(&pctl));
    println!("prefill phase shares % median dot={:.2} exp_denom_div={:.2} v={:.2}",
             median(&pshare[0]), median(&pshare[1]),
             median(&pshare[2]));
    print!("raw decode ctl_ms=");
    let mut i = 0;
    while i < dctl.len() { print!("{:.4},", dctl[i]); i += 1; }
    println!("");
    print!("raw prefill ctl_ms=");
    i = 0;
    while i < pctl.len() { print!("{:.4},", pctl[i]); i += 1; }
    println!("");
    println!("checksum decode={:016x} prefill={:016x}",
             checksum(&attn), checksum(&attnc));
}
'''

out = ("#![dialect(Rust)]\n"
       "// s714 attn phase micro: extracted shipped bodies, generated\n"
       "// by gen_micro.py from engine-v20-residue/engine.rt.\n"
       "use std::simd::prelude::*;\nuse std::time::Instant;\n\n"
       + guard + "\n\n" + decode + "\n\n" + dprof + "\n\n"
       + prefill + "\n\n" + pprof + "\n" + MAIN)
dst = os.path.join(HERE, "attn_phase_micro.rt")
open(dst, "w").write(out)
print("wrote", dst, len(out), "bytes")
