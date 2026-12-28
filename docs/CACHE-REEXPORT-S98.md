# Cache re-export after a green build (s98) — procedure + dry-run manifest

Status: procedure + local dry-run tooling only. **No upload was made,
no Colab session was touched, and no `google.com` subdomain was
contacted for this row.** The actual re-export stays a live-session
action (see "When this applies").

## Why this exists / when this applies

s98 ("Cache re-export after green build", 2026-12-26) came from the
Colab proved-build era: a cold Bazel logic+stdlib build cost ~1904 s
[Colab 2-core], so the warm Bazel caches were exported as a ~2.1 GB
sha-verified archive and restored into the next runtime for a
~±5 min resume instead of a cold rebuild (docs/GITHUB-ACTIONS.md,
docs/archive/OVERNIGHT-2026-12-26.md).

That context has partly moved on, and the procedure must say so:

- The proved gate now also runs on [GH Actions], whose
  `actions/cache` holds the compiler + Bazel disk/repository caches
  (7-day eviction, kept warm by the weekly schedule). A green
  [GH Actions] run needs **no** manual re-export — the save step in
  `.github/workflows/ci.yml` is the re-export.
- Manual re-export is only live during a **Colab proved-build
  session** (docs/QUEUE-HYGIENE.md: s98/s177 "only live during a
  Colab proved build"), or before deliberately moving a warm cache
  between machines.
- Deleting older public cache copies is a separate row
  (s99 ≡ s178) and needs Jon's explicit approval. This procedure
  never deletes anything.

So s98's durable deliverable is not an upload; it is a repeatable,
auditable procedure plus a manifest tool that proves *what would be
exported* before anyone moves 2 GB anywhere.

## Hypotheses

Written before implementing/running the manifest script (CLAUDE.md
rule 12, Jon 2026-12-27/28). All checks are local [VM], synthetic
trees only; no network, no upload, no `google.com`.

- H1 (determinism): two dry-runs over the same tree produce
  byte-identical manifest JSON (sorted paths, no wall-clock field by
  default), so a manifest diff means the cache changed, not the
  tool. Pass = identical bytes in `--self-test`.
- H2 (secret exclusion): planted secret-shaped files (`.env*`,
  `*token*`, `*secret*`, `*credential*`, `*.pem`, `*.key`,
  `id_rsa*`, `.netrc`) and symlinks are excluded from the manifest
  file list and reported only as counts by category — names of
  excluded files never appear. Pass = self-test tree with one of
  each yields zero such entries and no leaked names.
- H3 (no egress surface): the script contains no network/upload
  code path at all (no socket/urllib/http/subprocess imports), and
  URL-shaped arguments — including any `google.com` subdomain —
  are rejected with a nonzero exit. Pass = source scan in
  self-test + rejected-argument cases.
- H4 (size/part planning): manifest totals equal the exact sum of
  included file sizes, and the greedy part plan never exceeds
  `--max-part-bytes` per part (a single file larger than the cap is
  its own part and is flagged). This is what lets a ~2.1 GB cache
  be split for a size-limited destination *before* archiving.
  Pass = synthetic sizes incl. one oversize file.
- H5 (fail closed): a missing root, an empty (all-excluded) tree,
  or a `--verify` against a tampered/missing/extra file exits
  nonzero and writes no manifest. Pass = self-test negative cases.
- H6 (restore verification): `--verify MANIFEST` recomputes hashes
  over a restored tree and passes only on an exact
  path+size+sha256 match. Pass = round-trip in self-test, then
  tamper one byte and see it fail (H5).

## Procedure (live session; not executed for this row)

Preconditions — all must hold, else do not export:

1. The build is actually green, with evidence recorded (e.g.
   `BAZEL_EXIT:0`, crate `check` checksums, run URL/id labelled
   [Colab tN] or [GH Actions]). Exporting a cache from a red or
   half-finished build poisons every later restore.
2. Pins are recorded: repo commit, compiler commit + sha256,
   Bazel version (`.bazelversion`). A cache is only valid for the
   compiler/crate contents it was built from; the [GH Actions]
   cache key (`bazel-<compiler-commit>-<hashFiles('crates/**')>`)
   is the model.
3. Jon has approved the destination for this export. No approval =
   dry-run manifest only. Credentials, if any, go through the
   Secure Vault / connector flow — never pasted, never in the
   archive, never in the manifest.

Steps:

1. Quiesce the build: no Bazel server writing to the caches
   (`bazel --batch` builds, or `bazel shutdown`). Hashing a cache
   that is still being written produces a manifest that verifies
   against nothing.
2. Dry-run manifest over exactly the cache roots — Bazel disk
   cache, repository cache, and `~/.cache/bazelisk` (mirroring
   `.github/workflows/ci.yml`) — nothing else. In particular not
   `$HOME`, not the model GGUF, not any token/credential file:

   ```
   python3 tools/cache_reexport_manifest.py \
     --label proved-<date> --source-label "[Colab 2-core]" \
     --build-ref <repo-commit> --compiler-commit <commit> \
     --green-evidence "<BAZEL_EXIT:0 + checksums / run id>" \
     --out cache-manifest.json \
     <bazel-disk-cache> <bazel-repo-cache> ~/.cache/bazelisk
   ```

3. Read the manifest before archiving: total bytes (expect
   order ~2.1 GB for the full proved cache; a wildly different
   total means wrong roots), excluded-counts (any secret-shaped
   exclusion means stop and look — it should normally be zero
   inside cache dirs), symlink skips, and the part plan if the
   destination has a per-file cap.
4. Archive deterministically (sorted names, fixed mtime/owner,
   e.g. `tar --sort=name --mtime=@0 --owner=0 --group=0
   --numeric-owner` + zstd), split per the part plan if needed,
   and sha256 the archive and each part. Record those hashes with
   the manifest — in the handoff to Jon, not committed with any
   download codes/tokens (repo is public).
5. Upload only to the Jon-approved destination, only via its
   approved route. Colab rule (CLAUDE.md rule 9): never
   `google.com` subdomains; only `*.prod.r.colab.dev` runtime
   proxy + `googleapis.com` endpoints. Jon has no Drive space for
   multi-GB caches — download-to-VM was his chosen route last
   time; re-confirm rather than assuming.
6. Verify the restore before trusting it: sha256 each part/archive
   on arrival, extract into a *fresh* directory, run
   `tools/cache_reexport_manifest.py --verify cache-manifest.json
   <roots...>`, then a warm build. Gate: warm resume in minutes
   (~±5 min historically [Colab 2-core]), not a cold ~1904 s
   rebuild; if it rebuilds cold, the cache key/pins moved and the
   export is stale — say so, don't silently re-export over it.
7. Only after a verified restore may old copies be retired, and
   deletion of public copies still needs Jon's explicit approval
   (s99/s178). Keep the manifest + hashes with the session log so
   the next agent can audit what was moved.

Failure modes worth naming: exporting mid-write (step 1), wrong
roots inflating/deflating the total (step 3), secret-shaped files
swept in by a too-wide root (H2 counts), archive split/reassembly
corruption (step 6 hashes), and pin drift making a verified cache
useless (step 6 warm-build gate).

## Tool

`tools/cache_reexport_manifest.py` — stdlib only, dry-run by
construction (there is no upload mode to enable), `--self-test`
for the H1–H6 checks, `--verify` for restore checks.

## Hypotheses checked

Run [VM] 2026-12-28, synthetic trees only
(`python3 tools/cache_reexport_manifest.py --self-test`, exit 0,
plus a CLI smoke: dry-run manifest + `--verify` + rejected
`https://colab.google.com/...` argument exit 1 + unknown
`--upload` flag exit 2). Hypotheses were committed first
(`1d762a0`) before the tool existed.

| # | Predicted | Measured [VM synthetic] | Verdict | What it changes |
|---|---|---|---|---|
| H1 | byte-identical repeat manifests | identical bytes over 3-file tree | held | manifest diff = cache diff; safe to diff across sessions |
| H2 | secrets/symlinks excluded, names never listed | 8 planted secret-shaped files + 1 symlink excluded, counts only, no name in JSON | held | a too-wide root cannot silently sweep credentials into an export manifest |
| H3 | no network/upload code; URL args rejected | import scan clean (argparse/fnmatch/hashlib/json/pathlib/sys/tempfile only); `google.com` URL rejected exit 1, `--upload` unknown-flag exit 2 | held | dry-run is structural, not a flag someone can flip |
| H4 | exact totals; parts ≤ cap, oversize flagged | 370 B total exact; cap 100 B → parts ≤100 except one flagged 250 B single | held | split planning for a ~2.1 GB cache happens before archiving |
| H5 | missing/empty/tampered/extra fails closed | all four exit nonzero; tamper = 1-byte flip detected | held | no manifest/verify pass from a bad tree |
| H6 | `--verify` exact round-trip | 3 files / 370 B exact match; CLI smoke 1 file / 1234 B | held | restore check in step 6 is runnable as written |

Not measured / not claimed: a real ~2.1 GB cache manifest (hashing
time, real excluded-counts), archive/split/upload/restore, and the
warm-resume timing gate. Those need a live Colab proved session
and Jon's destination approval; the [GH Actions] cache path needs
none of it. s98's remaining live action is therefore conditional,
not pending routine work — coordinator may close the row on this
procedure+tool or keep it for the next Colab session.
