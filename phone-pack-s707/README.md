# s707 — Phone bench pack preparation (s209 prep; execution Jon-gated)

Overnight unblock lane (plan `docs/overnight-2026-12-29-plan.md` §6,
Reprioritization #2 item 7): s209 "Phone bench pack Termux" is blocked
(jewel-owned, not edited here); its preparation half is unblocked as
s707. Execution blocker is exactly Jon device time on the realme
11 Pro+ 5G (Dimensity 7050) — no [phone] number is claimed tonight.

Prep pieces already landed and archived (rule 13): s553 Termux build
preflight (`archive/phone-s553-termux-build/`), s554 ggml-only pinning
(`archive/phone-s554-pinning-prep/`), s555 fair engine-vs-ggml harness
(`archive/phone-s555-bench-harness/`), s180 pinning design
(`archive/bench-s180-phone-pinning/`), NEON oracle
(`archive/perf-neon/`). What was missing — and what s209 asked for —
is one pack that ties them together against the *current* shipped
engine (`engine-v20-residue`, gen_sha f32 `6f9867799d6f` / f16
`4a9dee8c4031`), with pinned hashes, a stepped idempotent run sheet,
and a send-back template, so Jon's phone session is one short script
instead of five archived dirs. This dir is that pack; it references
the archived scripts by path+sha256 (no copies to drift) and stages
them into one directory on demand.

## Hypotheses

Written before any s707 code/test runs (CLAUDE rule 12). [VM] =
script-logic tests on this machine; [phone] = pre-registered for
Jon's realme run, inconclusive until it exists.

- H1 (pack integrity) [VM]: `pack.py verify` passes on a clean
  checkout — every manifest file exists at its pinned sha256, the
  model pin matches `Qwen3-0.6B-Q4_K_M.gguf` 396,705,472 B /
  sha256 `ac2d9771…524a`, and a tampered/missing file fails named
  (path + expected vs actual), never silently. Why: hashes are
  computed from the archived files at pack-build time; risk is a
  stale pin after an archive move.
- H2 (idempotent staging) [VM]: `pack.py stage --out DIR` run twice
  produces byte-identical staged trees and the second run reports
  all files already-current (no rewrite); staging refuses a target
  under `/sdcard` or `/storage` (noexec) with a named error. Why:
  copy-if-hash-differs; Termux noexec storage is a known Jon-device
  failure class.
- H3 (plan honesty) [VM]: `pack.py plan` spawns nothing, writes
  nothing, and prints the stepped run sheet with per-step phone-time
  estimates totalling <=15 min of Jon time for the ggml-only path
  (s553 check + s554 go1 + send-back), with the engine arms clearly
  marked blocked-x86-only until an aarch64 rattle exists (s553
  verdict). No step claims a [phone] number.
- H4 (bench manifest) [VM]: the pack's `bench-manifest/1` JSON
  validates under `bench/harness/harness.py --check` (rule 14) with
  machine label `[phone t4]`, identity gate gen_sha `6f9867799d6f`
  + Paris, ggml arm `-ngl 0` (Mali Vulkan closed 2026-12-20/21).
  It is a template for Jon's session, not a result.
- H5 (phone, pre-registered, NOT run tonight): s553 `check` reports
  `READY_NEON_ONLY`/`BLOCKED_ENGINE_X86_ONLY` in <10 s; s554 `go1`
  ggml pinning arms complete in ~1-2 min with paired ratios vs
  G_unp4; identity/send-back files land under `~/s707-out/`.
  Inconclusive until Jon runs it; execution blocker = Jon device
  time (s209/s179 stay exactly that gated).

## Hypotheses checked

[VM t1] `test_pack.py` PASS; bench-manifest `--check` PASS.

- H1 held: verify PASS 10/10 pinned files; tampered staged file
  fails named MISMATCH with expected vs actual sha256.
- H2 held: stage twice byte-identical, second run 0 copied /
  all already-current; `/sdcard` target refuses named noexec.
  Staged layout preserves s554's `../bench-s180-phone-pinning`
  sibling import.
- H3 held: plan spawns/writes nothing, stepped sheet totals
  ~15 min phone for the ggml-only path, engine arms marked
  BLOCKED x86-only, no [phone] number claimed.
- H4 held: `bench-manifest/1` validates (`[phone t4]`, gen_sha
  `6f9867799d6f` + Paris identity, ggml `-ngl 0`); template only.
- H5 inconclusive (not run): phone execution remains exactly
  Jon device time. s209 (jewel) and s179 stay gated on that;
  this pack is the prep half s209 asked for, ready to hand over.
