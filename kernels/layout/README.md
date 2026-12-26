# Q4_K / Q6_K dequant block layout spec (s35, s36)

Executable specs, checked bitwise against llama.cpp's gguf-py dequantizer
(`python3 -I kernels/layout/test_layout.py`, needs `numpy` + `gguf`).

## Q4_K — `block_q4_K`, 144 B / 256 weights (4.5 bpw) — `q4k_layout.py`

| field | bytes | type |
|---|---|---|
| `d` | 0..2 | f16, scale of the 6-bit scales |
| `dmin` | 2..4 | f16, scale of the 6-bit mins |
| `scales` | 4..16 | 12 B: 8 × (6-bit sc, 6-bit m) packed |
| `qs` | 16..144 | 128 B, 4-bit weights, 2/byte |

- Subblock `j = i/32` (8 × 32). `(sc, m)` = ggml `get_scale_min_k4`:
  `j<4`: `sc = s[j]&63`, `m = s[j+4]&63`; `j≥4`: `sc = (s[j+4]&0xF) | (s[j-4]>>6)<<4`,
  `m = (s[j+4]>>4) | (s[j]>>6)<<4`.
- Weight: chunk `c = i/64`, byte `qs[32c + i%32]`, low nibble if `i%64 < 32` else high.
- Dequant (f32, ggml order, unfused): `y = (d*sc)*q - (dmin*m)`.
- Integer dot vs Q8_K: `T_sc = Σ_j sc_j Σ q4·q` (|·| ≤ 30723840), `T_m = Σ_j m_j·bsum32_j`
  (|·| ≤ 2048256), `vec_dot = d_q8·(d·T_sc − dmin·T_m)`. Q8_K `bsums` are per 16,
  so `bsum32_j = bsums[2j] + bsums[2j+1]`.

## Q6_K — `block_q6_K`, 210 B / 256 weights (6.5625 bpw) — `q6k_layout.py`

Byte layout, unpack table and integer T as in `kernels/q6k/DESIGN.md` §1–2
(verified there by `kernels/q6k/test_q6k_ref.py`). Scales are sequential:
subblock `j = i/16` uses `scales[j]`. Dequant (f32, unfused): `y = (d*sc)*(u-32)`.

## Results (2026-12-26)

- Q4_K: 2088 blocks (40 boundary incl. d = ±1, 0.5, 65504, 6.1e-5; 2048 random
  with any finite f16 d/dmin) bitwise equal to gguf-py.
- Q6_K: 2088 blocks, same construction, bitwise equal.
- Q4_K T_sc/T_m decomposition matches the float oracle dot (worst error 1e-8 of Σ|terms|).
- Note: a fused-multiply-add kernel differs from these in the last ulp; the
  integer kernel contracts stay exact, only the float epilogue is affected.
