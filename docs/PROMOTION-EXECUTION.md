# Promotion execution runbook (s335, 2026-12-27)

Executable form of `docs/PROMOTION-DECISION.md` option B
(recommended: `archive/engine-v19-optstrict-kvguard/`, default
`--kv f32`) or its kvauto successor. **Nothing here promotes
anything**; Jon picks B vs kvauto vs A/C first. Shipped stays
`engine-v17` until the promotion PR merges.

## 0. Preflight (any agent, before claiming)

```bash
python3 tools/check_promotion_prep.py   # s335 gate, must ALL PASS
python3 tools/check_transforms.py
python3 tools/check_links.py
```

The prep gate fails if the notebook/README shipped pointer
already flipped, either candidate dir is incomplete, its
`gates.txt` lost the f32 `6f9867799d6f` / f16 `4a9dee8c4031`
pins, or the notebook lacks a candidate spec (rule 11).
Identity on the exact dir being promoted:
`cd <candidate> && python3 check.py` (gen_sha both modes,
load-threads 1/2/4; score byte-identical; probe flips).

## 1. Promotion PR (pointer flip only, no new transform)

Claim a fresh kanban row first (own rows only). One PR:

1. Notebook (rule 11, same PR): parameters cell
   `ENGINE_DIR = "engine-v17"` → `"<candidate>"`; update the
   shipped-vs-candidates prose + reference numbers in
   `notebooks/README.md`; outputs cleared. Candidate specs
   already exist for both dirs, so no spec additions needed.
2. `README.md`: shipped-engine line + "Run engine-v17"
   section → candidate dir; keep v17 bench table as history
   (labelled, never re-compared across machines).
3. `docs/INDEX.md`: shipped row moves to candidate, snapshot
   sha bumped; `docs/RELEASE-v19-candidate.md` status →
   shipped (date + main sha after merge, follow-up commit);
   `docs/ADOPTION-2026-12-27.md` decision recorded verbatim.
4. If kvauto chosen instead of B: `--kv auto` T=4096 opt-in
   is thereby settled; default stays f32, f16 opt-in either
   way (short-ctx f16 dec 0.954 [VM t1] s296 — not default).
5. PR body: quiet summary (s296 attempt 6 [VM t1]: f32 paired
   pp 1.008 / dec 1.033, no regression, gain unsettled;
   sampler 1.79–1.82× s297), gen_sha pins, prep-gate output.
   CI green required (proved job skips by design).

## 2. After merge

- Build promoted dir unproved `-O3` pinned compiler on main;
  Paris QA + pp128/gen128 gen_sha both modes [VM t1].
- Execute the Colab notebook once end-to-end (never yet run);
  numbers `[Colab tN]`, ggml ratio only same-session.
- Kanban done-note = evidence (PR #, gen_sha, quiet table).
- Announce flag surface: `--kv f32|f16` (+`auto` if kvauto),
  `--load-threads`, loud `error: guard:` on extreme inputs,
  GGUF duplicate/overlap/opt-key clean-rejects.

## Rollback

Revert the pointer PR (notebook + docs back to `engine-v17/`;
no format migration, default gen_sha identical). Prefer
`archive/engine-v19-topk/` over plain v17 if a regression forces it:
plain v17 re-exposes the reachable i16 wrap and silent
NaN/zero modes. f16/load-threads users lose those flags;
f32 output stays exact.
