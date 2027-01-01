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
