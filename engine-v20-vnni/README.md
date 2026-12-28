# engine-v20-vnni (candidate, s416 decode lane)

Shipped `engine-v19-kvauto-decode2` + foreign-C VNNI decode
TU (`vnni_decode.c/.h`, 209 lines, copied from
`perf-vnni-decode/`, UNPROVED — Jo approved foreign-C
2026-12-28). `--vnni auto|off`, default auto; auto falls
back per-tensor to portable when CPU/shape unsupported,
off never builds/calls the TU path. Prefill untouched.
Build: `build.sh` (rattle bodies/object/imports + cc image
+ `rattle link --image`). Not promoted; promotion = Jo.

## Hypotheses

- H1 identity [VM t1]: `--vnni off` and `--vnni auto`
  pp128/gen128 gen_sha both `6f9867799d6f`; Paris correct
  both; f16 auto `4a9dee8c4031`.
- H2 decode [VM t1]: paired auto/off decode median
  1.20–1.35x (design c_step_est 0.74 minus ABI/scratch
  copy; contended absolutes unquotable, paired only).
- H3 prefill [VM t1]: paired pp median 0.97–1.03x
  (prefill path untouched; only load-time repack added).
- H4 load: auto load_s higher than off (extra decode+
  repack of every decode tensor, ~1.417x layout bytes
  coexisting with repack store); no gate, record only.

## Hypotheses checked

- H1 held: check.py ALL PASS [VM t1] — off/auto
  gen_sha `6f9867799d6f`, f16 auto `4a9dee8c4031`,
  Paris both, auto tensors=197 bytes=648,509,440.
  Two exactness fixes vs prototype: TU compiled
  `-ffp-contract=off -march=x86-64-v2` (prototype flags;
  FMA contraction broke ids) and Q6 epilogue association
  `(ad*d)*S` to match repack kernel (prototype had
  `ad*(d*S)`).
- H2 held (contended): paired auto/off decode median
  **1.214x** [VM t1], range 1.149–1.851, 7 AB/BA rounds
  pp128/gen128, loadavg ~1.1–2.0 (sibling lane);
  absolutes unquotable (off med 25.28, auto 29.72
  tok/s), paired median is the claim. Quiet rerun owed.
- H3 inconclusive: pp paired median 1.051x range
  0.929–1.610 — steal noise; prefill path untouched by
  construction.
- H4 held: load_s median auto 4.67 vs off 1.95
  (contended); RSS end ~1.11 GB auto vs ~0.47 GB off
  (TU layout coexists with repack store).
- Build 1,000,624 B; 3 simplify notes via object
  pipeline (attn f16/simd, quantize_block_scalar) vs 1
  via `rattle build` — pipeline difference, note only.
