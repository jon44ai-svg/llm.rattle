# s168 Qwen3-4B Q4_K_M download+validate+bench (RAM budget)

Jon approvals: model downloads lifted 2026-12-28 20:08 IST
("Lift both: allow VNNI + model downloads"); shipped engine
`engine-v20-vnni` (promoted 10:44 IST, gen_sha f32
`6f9867799d6f`). Base main `2a18c92`, branch
`quill/s168-qwen3-4b`. Model file stays outside repo:
`~/workspace/models/Qwen3-4B-Q4_K_M.gguf`.

Source (HF API `unsloth/Qwen3-4B-GGUF?blobs=true`, repo sha
`22c9fc8a8c7700b76a1789366280a6a5a1ad1120`, checked before
download): `Qwen3-4B-Q4_K_M.gguf`, size **2,497,281,312 B**
(2.326 GiB), LFS sha256
`f6f851777709861056efcdad3af01da38b31223a3ba26e61a4f8bf3a2195813a`.

## Hypotheses (before download/run)

- H1 identity: resumable download lands exactly
  2,497,281,312 B and sha256 matches the LFS oid above.
  Why: HF LFS oid is the content hash; any mismatch =
  corrupt/wrong file, stop.
- H2 arch metadata: GGUF `general.architecture=qwen3`,
  hidden 2560, layers 36, heads 32, kv_heads 8,
  head_dim 128, intermediate 9728, vocab 151936,
  rope theta 1,000,000, rms eps 1e-6, tied embeddings
  (no separate output tensor), ctx 40960 — matching the
  repo `config.json` fetched pre-download. Tensor count
  ~36*9+3 = 327 (7 matrices + 2 norms per layer, embed,
  final norm; +/- q/k/v norm tensors if present).
- H3 RAM gate [VM]: bench leg requires MemAvailable >=
  file+1 GiB = 3.326 GiB before the leg; abort+record
  otherwise. At claim time MemAvailable ~1.3 GiB
  (MemTotal 7.8 GiB, Balloon ~5.2 GiB), so the gate
  FAILS unless the balloon deflates. Why so strict:
  shipped engine off-mode RSS was ~1.24x file bytes and
  auto (VNNI TU unpacked u8, ~4.0 GB for 4B shapes:
  36 layers x ~101M + embed 389M elements) ~1.74x file
  bytes on 0.6B; 4B extrapolates ~3.0 GB off / ~4.3 GB
  auto — both above current MemAvailable, OOM would
  kill sibling lanes. ggml mmaps the file, so it can
  page, but decode would thrash page cache at
  MemAvailable << file size and numbers would be
  disk-bound, not comparable.
- H4 engine load/QA: if the RAM gate passes, shipped
  `engine-v20-vnni` (metadata-driven arch, CLAUDE rule
  10) loads 4B and answers Paris correctly; if any dim
  is hardcoded to 0.6B shapes, exact failure recorded
  verbatim. A small identity-safe loader fix is allowed
  only with 0.6B gen_sha `6f9867799d6f` regression PASS;
  otherwise follow-up row, no fix.
- H5 speed [VM t1] pp128/gen128, only if H3 gate passes:
  engine pp ~8-15 tok/s, decode ~4-8 tok/s (0.6B shipped
  [VM t1] pp ~65-75 / dec ~30 scaled by ~6.5x bytes/token
  and 36 vs 28 layers); ggml b13368 pp ~15-25 / dec
  ~7-11; paired engine/ggml pp 0.5-0.7, decode 0.6-0.85
  (0.6B fair ratios pp 0.54-0.86 / dec 0.65-0.77 by
  machine stratum). 3 interleaved rounds, paired ratios,
  flock bench lock, `/usr/bin/time -v` RSS per leg.
- H6 disk: 127 GiB free at claim; file 2.33 GiB, no
  disk risk.

Method notes: download `curl -C -` resumable; sha256
verify; GGUF metadata dump (header parse, no model load);
engine build per `engine-v20-vnni/build.sh` pinned
compiler; bench legs re-check MemAvailable immediately
before each leg and abort that leg if below gate.
Notebook rule 11: bench method/model here is a one-off
validation, shipped engine/compiler/model unchanged, so
no notebook change unless method changes durably.
