#!/usr/bin/env python3
"""s413/s414: shipped kvauto + Q4 slice-hoist/u8 + Q6 slice-hoist/u4.

Kernel-only: same layouts/converters, per-accumulator order
unchanged, integer exact. Q4 from perf-decode-next slice-u8
(stream med 1.014); Q6 applies slice-hoist + k-unroll4 to
r32-i8-2acci (untried combination).
"""
import os, re
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "engine-v19-kvauto", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")

def q4_kernel():
    L = []
    L.append("/// s413 slice-hoist+u8 (perf-decode-next): block slices")
    L.append("/// hoisted, k-unroll x8 per 16-col half; same 152 B")
    L.append("/// layout/converter/order as x16-u4, bit-identical S/M.")
    L.append("fn q4_sm_nib64(rep: &RepQ4Nib64, rg: usize, b: usize, act: &Q8K)")
    L.append("    -> (Simd<i32, 32>, Simd<i32, 32>, Simd<i32, 32>, Simd<i32, 32>) {")
    L.append("    let u_base = (rg * rep.blocks + b) * 256 * 32;")
    L.append("    let u = &rep.u[u_base..u_base + 256 * 32];")
    L.append("    let meta_base = (rg * rep.blocks + b) * 8 * 64;")
    L.append("    let scales = &rep.scales[meta_base..meta_base + 8 * 64];")
    L.append("    let mins = &rep.mins[meta_base..meta_base + 8 * 64];")
    for v in ("s_e","m_e","s_o","m_o"):
        L.append(f"    let mut {v} = Simd::<i32, 32>::splat(0);")
    L.append("    let mut j = 0;")
    L.append("    while j < 8 {")
    for v in ("acc_ae","acc_be","acc_ao","acc_bo"):
        L.append(f"        let mut {v} = Simd::<i16, 32>::splat(0);")
    for half, (ae, ao) in enumerate((("acc_ae","acc_ao"),("acc_be","acc_bo"))):
        lo = half * 16
        L.append(f"        let mut k = {lo};")
        L.append(f"        while k < {lo + 16} {{")
        for t in range(8):
            L.append(f"            let v{t} = Simd::<u8, 32>::from_slice(&u[(j * 32 + k + {t}) * 32..(j * 32 + k + {t}) * 32 + 32]).cast::<i16>();")
            L.append(f"            let q{t} = Simd::splat(act.qs[j * 32 + k + {t}] as i16);")
            L.append(f"            {ae} += (v{t} & Simd::splat(0x0f)) * q{t};")
            L.append(f"            {ao} += (v{t} >> Simd::splat(4)) * q{t};")
        L.append("            k += 8;")
        L.append("        }")
    L.append("        let moff = j * 64;")
    L.append("        let scale_e = Simd::<u8, 32>::from_slice(&scales[moff..moff + 32]).cast::<i16>().cast::<i32>();")
    L.append("        let scale_o = Simd::<u8, 32>::from_slice(&scales[moff + 32..moff + 64]).cast::<i16>().cast::<i32>();")
    L.append("        let mn_e = Simd::<u8, 32>::from_slice(&mins[moff..moff + 32]).cast::<i16>().cast::<i32>();")
    L.append("        let mn_o = Simd::<u8, 32>::from_slice(&mins[moff + 32..moff + 64]).cast::<i16>().cast::<i32>();")
    L.append("        let bs = Simd::splat(act.bsums[2 * j] as i32 + act.bsums[2 * j + 1] as i32);")
    L.append("        s_e += (acc_ae.cast::<i32>() + acc_be.cast::<i32>()) * scale_e;")
    L.append("        s_o += (acc_ao.cast::<i32>() + acc_bo.cast::<i32>()) * scale_o;")
    L.append("        m_e += mn_e * bs;")
    L.append("        m_o += mn_o * bs;")
    L.append("        j += 1;")
    L.append("    }")
    L.append("    (s_e, m_e, s_o, m_o)")
    L.append("}")
    return "\n".join(L) + "\n"

def q6_kernel():
    L = []
    L.append("/// s414 slice-hoist+k-unroll4 on r32-i8-2acci: block")
    L.append("/// slices hoisted; acc_a even / acc_b odd order kept,")
    L.append("/// same layout/converter, bit-identical T.")
    L.append("fn q6_t_r32(rep: &RepQ6, rg: usize, b: usize, act: &Q8K) -> Simd<i32, 32> {")
    L.append("    let c_base = (rg * rep.blocks + b) * 256 * 32;")
    L.append("    let c = &rep.c[c_base..c_base + 256 * 32];")
    L.append("    let meta_base = (rg * rep.blocks + b) * 16 * 32;")
    L.append("    let scales = &rep.scales[meta_base..meta_base + 16 * 32];")
    L.append("    let mut t_acc = Simd::<i32, 32>::splat(0);")
    L.append("    let mut j = 0;")
    L.append("    while j < 16 {")
    L.append("        let mut acc_a = Simd::<i16, 32>::splat(0);")
    L.append("        let mut acc_b = Simd::<i16, 32>::splat(0);")
    L.append("        let mut k = 0;")
    L.append("        while k < 16 {")
    for t in range(4):
        acc = "acc_a" if t % 2 == 0 else "acc_b"
        L.append(f"            {acc} += Simd::<i8, 32>::from_slice(&c[(j * 16 + k + {t}) * 32..(j * 16 + k + {t}) * 32 + 32]).cast::<i16>() * Simd::splat(act.qs[j * 16 + k + {t}] as i16);")
    L.append("            k += 4;")
    L.append("        }")
    L.append("        let dsum = acc_a.cast::<i32>() + acc_b.cast::<i32>();")
    L.append("        let scale = Simd::<i8, 32>::from_slice(&scales[j * 32..j * 32 + 32]).cast::<i16>().cast::<i32>();")
    L.append("        t_acc += dsum * scale;")
    L.append("        j += 1;")
    L.append("    }")
    L.append("    t_acc")
    L.append("}")
    return "\n".join(L) + "\n"

def main():
    src = open(SRC).read()
    src, n = re.subn(r"/// r64-nib-x16-u4.*?^}\n(?=\nfn matvec_nib64_q4)",
                     lambda m: q4_kernel(), src, flags=re.S | re.M)
    assert n == 1, ("q4 anchor", n)
    src, n = re.subn(r"/// T\[lane32\].*?^}\n(?=\nfn matvec_r32_q6)",
                     lambda m: q6_kernel(), src, flags=re.S | re.M)
    assert n == 1, ("q6 anchor", n)
    open(OUT, "w").write(src)
    print("wrote", OUT, len(src))

if __name__ == "__main__":
    main()
