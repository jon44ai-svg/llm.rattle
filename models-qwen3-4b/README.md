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

## Results

Download: single-stream resumable `curl -C -` from pinned
revision `22c9fc8a8c7700b76a1789366280a6a5a1ad1120`
(parallel chunk attempts stopped per Jon's specific-model
approval rule; chunk/.part leftovers removed, final file
only). Final 2,497,281,312 B, sha256
`f6f851777709861056efcdad3af01da38b31223a3ba26e61a4f8bf3a2195813a`
— exact match. GGUF dump: `gguf-dump.txt` (v3, 398
tensors, 32 kv; type counts F32 145 / Q6_K 37 / Q4_K 216;
tied embeddings, no `output.weight`).

Engine `engine-v20-vnni` built pinned compiler
(1,048,352 B, 3 simplify notes):
- `--vnni off` Paris PASS: config H=2560 L=36 NQ=32
  NKV=8 D=128 I=9728 V=151936 tied=true; "The capital of
  France is Paris." load_s 35.2 contended, RSS max
  2,787,120 KB, repacked_bytes 2,816,609,280.
  (`paris-off.txt`)
- `--vnni auto` (ulimit -v 6,000,000 KB cap): OOM-killed
  (rc -9) at RSS 4,303,496 KB during load, before Paris.
  Auto peak (portable repack 2.82 GB + VNNI TU ~4.0 GB
  unpacked u8) exceeds VM/cgroup RAM. Exact failure in
  `paris-auto-capped.txt`. No loader fix needed/attempted:
  arch is metadata-driven and off mode loads correctly.
  Follow-up row for auto-mode RAM (drop portable before
  TU build / stream TU build) + quiet auto bench.

Bench [VM t1 contended] pp128/gen128, engine `--vnni off`
vs ggml b13368, flock bench lock, RAM gate checked per
leg (all started legs MemAvailable 5.28-5.93 GB > gate
3.571 GB): rounds 0-1 paired complete, round 2 engine
complete then VM/service restart killed ggml leg;
post-restart MemAvailable 1.27 GB < gate, leg aborted
not rerun. Engine gen stops at EOS after 18 tokens
(decode_steps=17); ggml tg128 forced 128. Rates:
- r0 engine 4.59/4.57, ggml 15.87/6.63 tok/s pp/dec
- r1 ggml 16.28/6.66, engine 7.80/5.21
- r2 engine 7.90/5.29, ggml aborted (above)
- Paired (2 rounds): pp median ratio **0.384**
  (range 0.289-0.479), decode **0.736** (0.689-0.782).
  Absolutes contended (loadavg 3.38 at start), paired
  ratios only. RSS max engine 2,827,312 KB, ggml
  4,271,880 KB. Detail `bench-results.txt`, `bench.py`.
Notebook rule 11: no shipped engine/compiler/model or
durable bench-method change; notebook untouched.

## Hypotheses checked

- H1 held: exact size + sha256 match.
- H2 held: arch metadata exact; tensor count 398 =
  36*11+2 (q/k norms included), tied, ctx 40960.
- H3 held in spirit, gate timing differed: MemAvailable
  swung 0.09-5.9 GB with balloon (5.7 GB at worst);
  bench legs only started above gate; final ggml leg
  aborted below gate after restart. Auto-mode peak
  (~6.8 GB both stores) exceeds even gate+file budget —
  gate is necessary, not sufficient, for auto.
- H4 split: off-mode load+Paris held (metadata-driven,
  no hardcoded dims); auto load failed RAM (OOM rc -9),
  not arch. No fix in this row; follow-up added.
- H5 failed/inconclusive: engine off pp med 6.20 (pred
  8-15 auto), dec 4.89 (pred 4-8 held); ggml pp 16.08
  (pred 15-25 held), dec 6.65 (pred 7-11, just below);
  paired pp 0.384 (pred 0.5-0.7 failed — portable
  prefill, no VNNI), decode 0.736 (pred 0.6-0.85 held).
  Auto speed unmeasured (RAM), so H5 auto claim
  inconclusive; off-mode numbers are the record.
- H6 held: disk 119 GiB free after download.
