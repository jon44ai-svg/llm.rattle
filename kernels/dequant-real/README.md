# dequant-real — real Q4_K/Q6_K dequant matvec (2026-12-26)

Correctness + scalar timing slice on the real
`~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf` (396,705,472 B,
data_start 5,952,192, 310 tensors: Q4_K x168, Q6_K x29, F32 x113).
Unproved build; no Colab, nothing published.

Files: `oracle.py` (Python dequant oracle via
`llm.rattle/loader/gguf/gguf_ref.py:parse_file`), `dequant_real.rt`
(Rattle), `build.sh` (Tier-0 pattern from `../gguf-arena/build.sh`,
minus mapped/arena), `check.py`, `oracle.txt`, `rattle.txt`,
`check.txt`, built binary `dequant_real`.

Run: `bash build.sh && python3 oracle.py > oracle.txt &&
./dequant_real ~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf > rattle.txt
&& python3 check.py`

## Method

- Rattle reads the file directly (`std::fs::read`, whole file) and
  locates tensors **by name via a minimal header walk** adapted from
  `../gguf-arena/probe.rt` (magic/version, KV skip +
  `general.alignment`, tensor name/dims/type/offset, aligned
  data_start, span checks). No offsets passed from Python; full
  validated-parser integration is the engine slice.
- Dequant per ggml designs (`kernels/q4k-block/DESIGN.md`,
  `kernels/q6k/DESIGN.md`): Q4_K `w=(d*scale_j)*u-(dmin*min_j)`
  (6-bit scale/min unpack, low/high nibble subblocks); Q6_K
  `w=(d*scales[i/16])*(u-32)`, signed i8 scales, quadrant unpack.
  On-the-fly scalar f32, one f32 accumulator/row, sequential order,
  per-subblock `d*scale`/`dmin*min` hoisted.
- f16: no f16 type in core/alloc/std, so bit-exact integer
  conversion (sign/exp/frac rebias, subnormal normalisation loop,
  inf/NaN preserved) — same code as gguf-arena probe. Python oracle
  uses `struct '<e'`.
- Deterministic `x[i] = (((i*37+11)%17)-8)*0.125` both sides.
- Oracle prints f64 sum and `f32seq` (every op f32-rounded in the
  Rattle kernel's order, with bits).

## Correctness (CHECK PASS)

All 10 rows bit-identical to oracle f32seq; max rel diff vs f64
oracle 2.16e-6 (gate 1e-5). w0/w255 match. Tensor dims/offsets/bytes
from the Rattle header walk match `gguf_ref` exactly
(attn_q Q4_K 1024x2048 @135356608, attn_v Q6_K 1024x1024
@136536768, token_embd Q6_K 1024x151936 @5956288).

| row | value |
|---|---:|
| blk.0.attn_q 0..3 | 0.1117745787, 0.3201177716, 0.5558492541, -0.4580386877 |
| blk.0.attn_v 0..3 | 0.05186580122, -0.1981296241, -0.8160997629, -0.6664319038 |
| token_embd 151645 | -0.2119334340 |
| token_embd 9707 | -0.1696900874 |

## Timing (VM, single thread, shared AMD EPYC; best of rounds after warmup)

| matvec | shape | bytes | best | mean | GB/s | Gelem/s |
|---|---|---:|---:|---:|---:|---:|
| blk.0.attn_q Q4_K (30 rounds) | 2048x1024 | 1,179,648 | 2.32 ms | 2.39 ms | 0.508 | 0.902 |
| token_embd Q6_K logits (5 rounds) | 151936x1024 | 127,626,240 | 204.1 ms | 210.5 ms | 0.625 | 0.762 |

Repeat runs stable within ~1% (attn_q 2.319/2.323/2.324 ms; embd
204.9/206.8/204.1 ms best). Caveat: attn_q's 1.18 MB is
cache-resident across rounds; token_embd's 127.6 MB streams from
RAM, so its GB/s is the honest streaming number. Scalar f32 dequant
is ~22x below ggml AVX2 vec_dot (Q4_K 11.4, Q6_K 13.8 GB/s) and
~5x below Tier-0 portable-Simd integer kernels (2.58/3.74 GB/s) —
bounds-checked scalar indexing + f32 ops per element.

Tok/s implication: whole-model tensor bytes Q4_K 214,695,936 +
Q6_K 175,795,200 (+0.26 MB F32). At measured rates that is
0.423 + 0.285 = **0.71 s/token of matvec alone => ~1.4 tok/s
ceiling** for scalar f32 dequant decode on this VM core, before
norms/attention/overhead (tied embd counted once, as logits).
token_embd alone (204 ms) caps decode at 4.9 tok/s; attn_q alone is
2.32 ms/layer x28 = 65 ms/token. SIMD/asm integer kernels are not
optional for usable decode.
