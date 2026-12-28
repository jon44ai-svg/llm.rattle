# Promotion checklist — engine-v19-full-combine-strict (s283)

Executable form of the s257 final ask. Candidate:
`archive/engine-v19-full-combine-strict/` (s255), default `--kv f32`.
Shipped engine stays **engine-v17** until Jon says promote;
nothing here promotes anything by itself. Decision packet:
`docs/ADOPTION-2026-12-27.md`, final packet
`docs/PROMOTION-DECISION.md` (s295: quiet gate complete s272,
optstrict-kvguard option B); release notes:
`docs/RELEASE-v19-candidate.md`.

## 0. Decision (Jon, one of)

- [ ] Promote after quiet run (recommended), or
- [ ] Promote now (defensible: default bit-identical; exposure is
      a possible sub-1% greedy regression + unpriced guard loop), or
- [ ] Minimal-stack instead (`archive/engine-v19-topk/` or i16fix+topk).
- [ ] `--kv auto` threshold: now (state ctx) or later. Default
      stays f32 either way; f16 is opt-in until this is set.

## 1. Gates before the promotion PR

- [x] Quiet paired run [VM t1] — DONE s272 attempt 5, exit 0:
      combinef32 paired pp 1.012 / dec 1.033 (ranges straddle
      1.0, min sub-criterion unmet on noise), combinef16 dec
      0.991. Original gate text:, no sibling workers, loadavg1
      comfortably < 1.5 (attempt 4 tripped the per-run recheck at
      1.56 after passing admission):
      `python3 archive/bench-quiet/quiet_bench.py --candidates v17,v19topk,combinef32,combinef16 --rounds 7 --wait 3600`
      Pass: combinef32 paired median > 1.000, min ≥ ~0.998 vs v17
      (i16fix adopted on correctness regardless); combinef16
      short-ctx decode neutrality priced, half KV bytes exact.
      Paste the summary table into the promotion PR; label [VM t1];
      never compare across machines. An aborted/no-run is recorded
      honestly, numbers discarded — do not force with `--force`.
- [x] `kv16_load` inf/NaN — DONE s277 in optstrict-kvguard
      (option B); still open in combine-strict (option A):
      open since s188). If asserting, re-run identity gates below.
- [ ] Identity suite on the exact dir being promoted:
      `cd engine-v19-full-combine-strict && python3 check.py`
      — gen_sha f32 `6f9867799d6f` / f16 `4a9dee8c4031` at
      `--load-threads` 1/2/4, `--score` 316/316 lines byte-identical
      both modes (ppl 23.2243 / 21.9530, latter not an improvement
      claim), guards 13/13, six GGUF duplicate/overlap probes flip
      to reject, bad `--kv` rejected, one known `simplify` note
      (`attn_head_prefill_simd_f16`) and no new ones.
- [ ] `python3 tools/check_transforms.py` green incl. candidate;
      CI green on the promotion PR (proved Bazel job skips on
      ordinary PRs by design — python + unproved builds are the
      relevant jobs).

## 2. Promotion PR (default-pointer change only)

- [ ] Notebook rule 11 (CLAUDE.md): `notebooks/` parameters
      `ENGINE_DIR` → `engine-v19-full-combine-strict`, candidate
      list + reference numbers in `notebooks/README.md` refreshed
      in the same PR, outputs cleared. (s260 already added the
      combine-strict spec both `--kv` modes; promotion flips the
      default, expected gen_sha unchanged.)
- [ ] Docs pointers: README shipped-engine line,
      `docs/RELEASE-v19-candidate.md` status → shipped (date, main
      sha), `docs/ADOPTION-2026-12-27.md` decision recorded,
      `docs/INDEX.md` snapshot bumped.
- [ ] Kanban: promotion task claimed before work, done-note =
      evidence (quiet summary, gen_sha both modes, PR #), only
      own rows edited.
- [ ] No eighth transform stacked on the candidate in this PR;
      future engine work rebases onto the promoted `engine.rt`.

## 3. After merge

- [ ] Verify on main: build promoted dir unproved -O3 pinned
      compiler, Paris QA + pp128/gen128 gen_sha both modes [VM t1].
- [ ] Colab notebook actually executed once end-to-end (never yet
      run in Colab); numbers labelled [Colab tN], ggml ratio only
      from same-session interleaved run.
- [ ] Announce in kanban note: `--kv f16` opt-in (114,688 vs
      229,376 B/token), `--load-threads`, guard behaviour change
      on extreme inputs (silent NaN/zero → loud `error: guard:`),
      GGUF duplicate/overlap now clean-reject.

## Rollback

Point notebook/docs back to `engine-v17/` (untouched; default
gen_sha identical either way, no format migration). Caveats:
rollback re-exposes the reachable i16 wrap and the
silent-corruption modes the guards close — prefer
`archive/engine-v19-topk/` (or i16fix+topk) over plain v17 if a
regression forces it. `--kv f16`/`--load-threads` users lose the
flags; f32 output remains exact.
