# Colab proved-build cache re-export after green (s177) — dry-run gate

Status: procedure + local dry-run gate only. **No Colab session was
touched, nothing was uploaded or downloaded, and no Google-domain
Colab host was contacted** (CLAUDE.md rule 9: live Colab work goes
only via `*.prod.r.colab.dev` runtime proxy + `googleapis.com`
endpoints). The actual re-export remains a live-session action that
needs Jon's destination approval.

## Scope vs s98 (disjoint)

s98 (`docs/CACHE-REEXPORT-S98.md`,
`tools/cache_reexport_manifest.py`, done) is the generic layer:
deterministic manifest, secret/symlink exclusion, part planning,
restore `--verify`, no egress surface. s177 does not redo or edit
any of that. s177 is the Colab proved-build-specific layer on top:

- Was the proved build actually green, for all five proved crates,
  at the pinned compiler, before anyone exports its cache?
- Are the three cache roots the proved-build roots (Bazel disk
  cache, repository cache, bazelisk), in order, non-trivially sized
  — not the ~210 MB near-empty cache that poisoned the v1
  [GH Actions] exact key (`.github/workflows/ci.yml` proved job)?
- Does the export carry a cache key / provenance that a later
  restore can match against the pins, mirroring the [GH Actions]
  key `bazel-v2-<compiler-commit>-<hashFiles('crates/**')>`?

Context: cold Bazel logic+stdlib build ~1904 s [Colab 2-core];
warm exported cache ~2.1 GB, resume ~±5 min [Colab 2-core]
(docs/CACHE-REEXPORT-S98.md, docs/GITHUB-ACTIONS.md). A green
[GH Actions] proved run needs no manual re-export (its save step,
`success()`-only, is the re-export). Manual re-export is only live
during a Colab proved-build session (docs/QUEUE-HYGIENE.md).
Deleting old public copies is s99/s178 and needs Jon's approval;
this procedure never deletes.

## Hypotheses

Written and committed before implementing/running the s177 gate
(CLAUDE.md rule 12, Jon 2026-12-27/28). All checks local [VM],
synthetic Colab-shaped trees only; no network, no upload.

- H1 (green gate): an evidence record passes only if
  `bazel_exit == 0`, all five proved crates
  (`q4k-asm`, `q4k-block`, `q6k-block`, `matvec-proved`,
  `matvec-q6-proved` — the CI proved target list) are in
  `checks_passed`, and `jobs <= 2` with a `[Colab ...]` source
  label. Any missing crate, nonzero exit, or non-Colab label
  fails closed (nonzero exit, no plan written). Why: exporting a
  red/partial proved cache poisons every later restore, exactly
  the v1 exact-key failure in CI.
- H2 (pin gate): `compiler_commit` and `compiler_sha256` in the
  evidence must equal the pins parsed read-only from
  `.github/workflows/ci.yml` (`OPENRATTLE_COMMIT`,
  `COMPILER_SHA256`); a one-character drift in either fails
  closed. Why: a cache is only valid for the compiler it was
  built with; pin drift makes a verified cache useless.
- H3 (roots + size floor): exactly three roots, basenames
  `bazel-disk-cache`, `bazel-repo-cache`, `bazelisk` in that
  order, each containing ≥1 includable file; total below the
  floor (default 500 MB, between the ~210 MB near-empty poison
  cache and the ~2.1 GB real one) fails closed unless the
  explicit `--synthetic` dry-run flag is given, and `--synthetic`
  is recorded in the plan so it can never pass as a real export.
  Wrong name/order/count fails closed.
- H4 (cache key + determinism): the plan's cache key is
  `bazel-v2-<compiler_commit>-<crates_hash>` where `crates_hash`
  is sha256 over sorted `crates/<proved-crate>/**` relative paths
  + contents (local analogue of CI `hashFiles('crates/**')`,
  restricted to the five proved crates); two runs over the same
  tree/evidence/crates produce byte-identical plan JSON, and
  flipping one byte in a proved crate changes the key. Why: a
  restore must be able to tell "same pins, same crates" from
  drift without trusting a filename.
- H5 (composition, no new egress): the gate reuses the s98
  manifest builder (imported, not copied) for file list, totals,
  exclusions and part plan; the s177 script itself contains no
  network/upload/subprocess code, rejects URL-shaped arguments,
  and rejects evidence records carrying secret-shaped keys
  (`*token*`, `*secret*`, `*credential*`, `*password*`) without
  echoing their values. The emitted plan states `dry_run: true`,
  `upload: "none"`, and next steps naming only
  `*.prod.r.colab.dev` + `googleapis.com` as live routes.
- H6 (restore-side check): a plan produced from a synthetic tree
  verifies against a byte-identical copy of that tree via the
  s98 manifest hash recorded in the plan, and fails after a
  one-byte tamper in the copy. Why: the export is only worth
  moving if the restore side can prove exactness (s98 step 6).

## Procedure (live session; not executed for this row)

Preconditions: proved build green in a live Colab session reached
only via `*.prod.r.colab.dev` + `googleapis.com`; Jon has approved
the export destination (no Drive space for multi-GB caches —
download-to-VM was his chosen route last time; re-confirm);
credentials, if any, via Secure Vault/connector, never in the
archive, evidence, or plan. Repo is public: no download codes or
tokens in anything committed.

1. In the Colab session, after the proved build + binary/oracle
   checks pass (`--jobs=2` on 2 vCPU), record evidence JSON:
   `bazel_exit`, `checks_passed` (five crates), `compiler_commit`,
   `compiler_sha256`, `bazel_version`, `repo_commit`, `jobs`,
   `source_label` (e.g. `[Colab 2-core]`). Quiesce Bazel
   (`--batch` builds or `bazel shutdown`) before hashing.
2. Dry-run gate over exactly the three roots, nothing else (not
   `$HOME`, not the GGUF, not credential files):

   ```
   python3 tools/colab_proved_reexport_s177.py \
     --evidence evidence.json --out reexport-plan.json \
     <bazel-disk-cache> <bazel-repo-cache> ~/.cache/bazelisk
   ```

   Read the plan: cache key, total bytes (expect order ~2.1 GB;
   the 500 MB floor is a poison guard, not a target),
   excluded-counts (secret-shaped exclusions should be zero —
   stop and look if not), part plan vs destination cap.
3. Archive deterministically and hash archive + parts per s98
   step 4; record hashes with the plan in the handoff to Jon.
4. Move only to the Jon-approved destination via its approved
   route; live Colab traffic only via `*.prod.r.colab.dev` +
   `googleapis.com`.
5. Verify restore before trusting it (s98 step 6 + H6): hashes on
   arrival, extract fresh, manifest `--verify`, then warm build.
   Gate: resume in minutes (~±5 min historically [Colab 2-core]),
   not a cold ~1904 s rebuild; cold rebuild = pins/key moved,
   export is stale — say so, don't silently re-export over it.
6. Old copies retired only after a verified restore, and public
   deletion still needs Jon's explicit approval (s99/s178).

## Tool

`tools/colab_proved_reexport_s177.py` — stdlib only, dry-run by
construction (no upload mode), `--self-test` for H1–H6,
`--verify-plan` for the H6 restore-side check. Reuses
`tools/cache_reexport_manifest.py` (s98) by import; edits nothing
outside its own two files (this doc + the tool).

## Hypotheses checked

Run [VM] 2026-12-28, synthetic trees only
(`python3 tools/colab_proved_reexport_s177.py --self-test`, exit 0;
s98 self-test re-run exit 0; CLI smoke: synthetic plan +
`--verify-plan` exit 0, below-floor without `--synthetic` exit 1,
Google-domain Colab URL argument exit 1, unknown `--upload` flag
exit 2). Hypotheses were committed first (`b757d95`) before the
tool existed. One test bug found and fixed during the run: the
pin-drift case prepended `0`, but the real pin already starts
with `0` (`01736db1...`), so it was not a drift; the flip now
forces a different first character. That was a test bug, not a
gate pass — H2 was re-run after the fix.

| # | Predicted | Measured [VM synthetic] | Verdict | What it changes |
|---|---|---|---|---|
| H1 | only bazel_exit 0 + 5 crates + jobs<=2 + [Colab label passes | exit 1, 4/5 crates, jobs=4, [VM] label each fail closed; full record passes | held | red/partial proved cache cannot reach the manifest step |
| H2 | evidence pins must equal ci.yml pins | one-char drift in commit or sha256 each fails closed (after test-flip fix above) | held | pin drift is caught before export, not at restore |
| H3 | 3 named roots in order, each non-empty, 500 MB floor unless recorded --synthetic | 2 roots and swapped order fail; 1000 B total fails without --synthetic (CLI exit 1), passes with `synthetic: true` in plan; files_per_root [1,1,1] | held | near-empty poison cache (~210 MB class) cannot pass as real |
| H4 | CI-shaped key, byte-identical repeat plans, crate byte flip changes key | key `bazel-v2-01736db1...-02003a9a...` over real `crates/`; repeat plans identical; flip changes hash | held | restore can match pins+crates from the plan alone |
| H5 | reuse s98 manifest; no network/upload/subprocess; URL + secret-key evidence rejected, values not echoed | import scan clean; secret-shaped key fails, planted value absent from plan; URL exit 1, `--upload` exit 2; plan `dry_run: true`, `upload: "none"`, routes only `*.prod.r.colab.dev` + `googleapis.com` | held | dry-run is structural; no credential surface added |
| H6 | plan verifies vs identical tree, fails on 1-byte tamper | verify-plan OK 3 files/1000 B; tamper exit 1 | held | restore-side exactness check runnable as written |

Not measured / not claimed: a real ~2.1 GB Colab cache (hashing
time, real excluded-counts, whether 500 MB is the right floor for
a partial-but-valid cache), archive/split/move/restore, and the
warm-resume timing gate. Those need a live Colab proved session
(via `*.prod.r.colab.dev` + `googleapis.com` only) and Jon's
destination approval; the [GH Actions] proved path needs none of
it. s177's remaining live action is therefore conditional, not
pending routine work — coordinator may close the row on this
procedure+gate or keep it for the next Colab session.
