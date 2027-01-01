# s686 Qwen3-4B engine-v20-vnni auto-mode RAM

Base main 025a62d, branch jewel/night-s686-ram. From s168:
4B auto OOM rc-9 RSS 4.30GB; off Paris PASS RSS 2.79GB
(portable repack 2,816,609,280 B); TU unpacked-u8 est
~4.03GB for 4B shapes. Code read before experiments:
TU already builds before portable (portable only for
fallback tensors when TU wins decode), so remaining peak
extras are (a) vnni_build_one full-tensor scratch
(orig bytes + u rows*cols + meta; wout Q6 151936x2560
~= 319MB orig + 389MB u) coexisting with TU-so-far, and
(b) auto dispatch bench repacking representative portable
wout+gate0 AFTER all TU built (+~400MB wout Q6 repack),
dropped only after bench if TU wins. TU alone (~4.03GB)
can also exceed MemAvailable while portable (2.82GB) fits.

## Hypotheses (before experiments)

- H1 identity [VM host t1]: 0.6B on-disk model
  (sha256 ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a)
  check.py ALL PASS, gen_sha 6f9867799d6f all modes,
  f16 auto 4a9dee8c4031, Paris all modes. Why: streaming
  chunk fill + bench reorder + RAM guard change load
  order/allocation only, no arithmetic.
- H2 peak RSS 0.6B auto [VM host t1]: HWM drops from
  prior 867,604KB (representative copies) toward
  TU 648.5MB + chunk scratch (<=~16MB) + runtime,
  i.e. HWM <= ~730MB; end RSS ~662MB unchanged.
- H3 4B auto Paris: PASS within MemAvailable IF 4B file
  on disk and MemAvailable >= portable+margin; peak =
  min(TU, portable) path + chunk scratch, never
  TU+portable. Pre-check 2027-01-01: 4B GGUF NOT in
  ~/workspace/models (only 0.6B), no ggml binary found,
  MemAvailable ~0.33GB (other workers) — gate may be
  un-runnable tonight; then record blocked, do not
  download (on-disk only), do not claim done.
- H4 speed [VM host t1, contended by pod/other workers]:
  paired auto/off 0.6B pp/dec medians within noise of
  prior lanes (pp ~2.2-3.1x, dec ~1.21x); load_s auto
  not worse than ~+20% (chunked reads). Paired vs ggml
  only if ggml binary+4B present; absolutes unquotable
  under contention, paired ratios only, host labelled.
- H5 RAM guard: with MemAvailable artificially below
  TU+margin but above portable+margin (simulated via
  env override for test), auto skips TU, prints reason,
  Paris PASS, gen_sha unchanged; override unset =
  /proc/meminfo. Why: auto must never OOM when the
  portable path fits.

Plan (ponytail): (1) stream TU build in row chunks via
shell+fill-rows C ABI, scratch O(chunk); (2) auto bench
representatives BEFORE building remaining TU, drop reps
on TU win; (3) auto RAM guard from shape-estimated
TU/portable bytes vs MemAvailable: TU doesn't fit but
portable does -> portable-only; both fit singly but not
together -> force TU decode (drop portable) even if
bench prefers portable. No proof/kernel arithmetic
change; foreign TU stays UNPROVED; no promotion.
Notebook rule 11: engine version/compiler/model/bench
method unchanged; check notebooks/README wording.

## Results [VM EPYC-9D25 t1, contended pod/other workers]

Build 1,067,200 B, same 3 simplify notes. Changes:
(1) TU build streamed in 1024-row chunks
(`vnni_mat_create_shell`+`vnni_mat_fill_rows`, create =
wrapper; validation per chunk, free+fallback on reject);
(2) auto dispatch bench builds representative TU+portable
first, drops portable on TU win, then builds remaining
TU; (3) auto RAM guard (`vnni_ram` banner): shape-estimated
TU/portable bytes vs MemAvailable (256MiB margin;
`LLMRATTLE_MEMAVAIL_BYTES` override for tests/cgroups).
TU doesn't fit but portable does -> portable-only;
both fit singly, not together -> TU decode forced over
a portable bench win. Explicit modes never overridden;
unknown MemAvailable fails open. No arithmetic/proof
change; foreign TU still UNPROVED; no promotion.
Notebook rule 11: version/compiler/model/bench method
unchanged; one-line RAM-guard note in notebooks/README.md.

- check.py ALL PASS: gen_sha 6f9867799d6f all five modes,
  f16 auto 4a9dee8c4031, Paris all modes, tensors=197
  bytes=648,509,440 (tu_est exact).
- Auto Paris HWM 715,308-716,188KB (was 867,604KB),
  end RSS ~662.6MB; all-mode HWM 706,168KB.
- Guard test override 800MB: guard=portable-only,
  tensors=0, Paris PASS, HWM 476,792KB. Override 1.2GB:
  guard=tu-only-if-bench-portable, TU chosen by bench.
- Bench harness manifest.json/result.json/raw, 3 rounds
  paired auto/off pp128/gen128 [VM EPYC-9D25 t1
  contended]: pp paired median 2.1197x (auto med 51.0,
  off 24.06 tok/s, A/A 0.9933), tg paired 0.9992x
  (12.75 vs 12.46, A/A 1.0305), identity_ok both.
  Absolutes unquotable (contention); no ggml leg:
  no llama-bench binary and no 4B GGUF on disk.
- 4B gate NOT run: ~/workspace/models has only 0.6B
  (sha256 verified ac2d9771...d524a); on-disk-only rule
  forbids download; MemAvailable swung 0.15-1.19GB
  during lane. Remaining gate: with 4B file present and
  MemAvailable >= ~4.6GB, auto Paris (expect TU path,
  peak ~4.03GB+chunk) and, at MemAvailable 3.1-4.3GB,
  portable-only Paris; paired [VM host t1] pp/dec vs
  ggml. Row stays doing until that runs.

## Hypotheses checked

- H1 held: check.py ALL PASS, gen_sha pins exact.
- H2 held: auto HWM ~716MB <= ~730MB predicted,
  -152MB vs representative-copy peak.
- H3 inconclusive/blocked: 4B file absent on disk;
  mechanism verified at 0.6B scale (H5), 4B run owed.
- H4 split: pp 2.12x just below 2.2-3.1 prior range,
  tg 0.999x vs ~1.21 prior — failed under contention
  (A/A tg 1.03, absolutes ~half quiet); load path
  unchanged in kind (vnni_s 2.4-3.5s contended).
  Quiet rerun owed with 4B/ggml gate.
- H5 held: override tests above, Paris PASS both.
