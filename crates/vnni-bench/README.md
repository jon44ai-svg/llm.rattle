# vnni-bench (s285) — proved vnni_dot vs C twins, CI only

Proved single-accumulator `vpdpbusd` dot (`crates/vnni-dot-proved`,
s284) benched against C intrinsics twins: c1 single accumulator
(instruction twin), c4 four accumulators (ceiling). Same data
(w=((i*37+11)%255)-127, v=(i*17+5)%16), shapes row256 / row1024 /
row3072 / cache (65536) / stream (16Mi chunked 65536), best of 5
after warmup, checksums must match exactly. Runs in the proved CI
job (dispatch/schedule) on GH Actions; runner must have
AVX512 VNNI+VBMI2 or the step skips with a report (proved binary
would SIGILL). Numbers labelled [GH Actions t1 + runner CPU];
never compare across machines.

## Pre-registered hypotheses (2026-12-28, before first dispatch)

- H1: proved ≈ c1 within ~10% at cache/stream (same instruction
  stream; call/horizontal-sum overhead differs at row256, proved
  may trail more there).
- H2: c4/c1 ≈ 1.6–2.0x at cache (dependency-chain bound, from
  [VM t1] twin data: single-acc maddubs 29.5 vs 4-acc 56.4
  Gelem/s), ≈ parity (0.9–1.1x) at stream (bandwidth bound).
- H3: checksums identical all variants/shapes; objdump shows
  vpdpbusd in proved binary.

Colab notebook: not updated — bench method does not change
engine/compiler/model (CLAUDE rule 11 scope).
