# Queue audit — 2026-12-27 (s195)

Snapshot: base `f09e55e` (PR #55 merged), `.kanban/items.jsonl`
last-line-wins. This audit does not edit the kanban; proposed rows
below are for the parent/Jon to add or reject.

## Counts

| Status | Count |
|---|---:|
| done | 153 |
| todo | 26 |
| doing | 7 |
| blocked | 5 |
| total | 191 |

Headline: **26 todo, 0 claimable right now** without crossing a
lane, a download gate, a device requirement, or stale-ops scope.
The refill rule (≥100 todo when ≤10 remain) has not literally
triggered, but its intent has: the claimable queue is empty.

## Todo by category (26)

| Category | n | IDs | Disposition |
|---|---:|---|---|
| Other agent's lane | 1 | s32 | Leave: Q6_K asm is commandcode's delivery lane. |
| Model download gated | 3 | s69, s167, s168 | Needs Jon download authorisation. s69 duplicates s167 (1.7B download+verify vs download+validate+QA+bench) — merge into s167, retire s69. s168 (4B) also needs a RAM-budget check first. |
| Stale Colab/overnight ops | 11 | s96–s104, s177, s178 | s96–s104 are the 2026-12-26 overnight run's operating checklist (token refresh, keep-alive, cache re-export, stop runtime, 07:00 report…); that run is over. Archive/close as stale, or fold the still-useful parts (token refresh, cache re-export) into the Colab notebook README as a runbook. s99 and s178 are the same Gofile deletion — deduplicate to one row, and it still needs Jon's explicit approval before any deletion. s177 (proved-build cache re-export) is only live during a Colab proved build. |
| Qwen 3.5/3.8/4 gated | 9 | s106–s111, s113–s115 | Explicitly gated on Jon authorising downloads (2026-12-26 note). Keep as the post-MVP roadmap; do not claim. Design-only slices (arch diff from public docs) could be split out if Jon wants pre-work, labelled unverified like s170. |
| Phone device required | 2 | s179, s180 | Needs Jo's realme (Termux). Keep; prep work that needs no device is proposed below (R16). |

## Doing / blocked (for context)

- Doing (7): commandcode s136/s140 (don't edit); jewel s155/s175
  (authored/blocked on worktree execution-risk approval from Jo);
  jewel s188/s189/s190 (wave 7, landing after this snapshot).
- Blocked (5): claude s38/s42; jewel s164/s165/s166 — all three
  unblocked by one thing: restoring pinned llama.cpp `2d190d496`
  (procedure + our-side artifacts already merged). That is the
  cheapest unblock in the queue; it needs a download/build decision.

## Proposed refill (meaningful, each with a gate)

Priority A = unblocks adoption or the north star (faster than ggml);
B = correctness/proof debt; C = infra/prep. Suggested IDs continue
from the current max; assign on insertion.

### A — adoption & speed

1. **Quiet paired re-bench, full candidate set** (archive/bench-quiet run,
   loadavg-gated). Gate: loadavg1 ≤1.5 throughout, gen_sha single-
   valued; adoption table updated with paired medians [VM t1].
   (s190 is the first attempt; this is the recurring gate, not a
   one-off.)
2. **v19 promotion decision + default-engine swap** once (1) lands.
   Gate: Jon's call recorded; notebook params updated same PR
   (rule 11); gen_sha unchanged.
3. **KV-f16 flag in v19 + long-ctx bench** (ctx4k/8k, quiet).
   Gate: s188 quality verdict + paired decode/prefill at ctx≥4k;
   inf/NaN policy asserted or documented.
4. **Real-KV replay for KV-Q8** (dump K/V from engine, replay
   s150 variants). Gate: cos_min ≥0.99, KL_max ≤1e-2 at ctx4k
   before any integration; include K-q8i+V-f16 hybrid.
5. **Slim Q6 repack** (logits is 22.66% of decode, bandwidth-
   shaped per s122). Gate: bytes/step down, gen_sha identical,
   paired [VM t1] quiet.
6. **Measured dispatch integration** (s133 policy: VNNI-256 here,
   AVX2 on 3450U; never widest-first). Gate: CPUID+XCR0 ladder
   unit tests + paired bench on both ISA paths available.
7. **Small-n batched verify kernel spike** (s169 gate). Gate:
   c(k=4) ≤2.2 decode steps paired + bit-identical logits, else
   speculative stays NO-GO.
8. **Hugepage arena** (consolidate RepStore into one 2 MiB-aligned
   bump arena, s156). Gate: upstream `advise_pages` or labelled
   workaround; in-engine paired A/B quiet; gen_sha identical.
9. **Parallel load (warm path)** per s158 design. Gate: load_s
   paired warm [VM t4], bit-identical repack, cold regression
   check disclosed.

### B — correctness & proof

10. **Larger perplexity corpus** (multi-text, ≥4k tokens) for
    numerics-changing candidates. Gate: detects ~0.01 NLL;
    baseline reproduces s83 on Gettysburg slice.
11. **QA regression suite** (fixed prompts, expected substrings/
    ids) runnable in CI-time budget. Gate: v17 passes; kvf16 and
    v19 results recorded.
12. **GGUF loader fuzz/robustness** (truncated/corrupt headers,
    metadata-driven arch params). Gate: no crash/OOB on corpus;
    clean errors.
13. **Tokenizer round-trip fuzz** (random unicode/bytes, special
    tokens). Gate: decode(encode(x)) identity where defined;
    mismatches catalogued.
14. **Producer-obligation discharge** (s173/s174: finiteness/
    non-tiny amax at every quantize site; fused/prefill/SIMD
    producers). Gate: asserts or proof per site; AllQ8 chain
    closed or gaps re-listed.
15. **Softmax/RMSNorm extreme guards** (s176/s175 recommendations:
    denom>0 assert or mx=scores[0]; ss-overflow policy). Gate:
    extreme-input tests; gen_sha unchanged on normal inputs.

### C — infra & prep (no device/download needed)

16. **Phone bench pack** for s179/s180: Termux build script,
    pinned hashes, run sheet, results template. Gate: script
    dry-run/shellcheck on VM; on-device steps ≤15 min of Jo time.
17. **llama.cpp restore decision + build** (unblocks s164–s166).
    Gate: pinned `2d190d496`, hash-verified, three deltas quoted
    [VM t1] or misalignment diagnosed. Needs Jon go-ahead for the
    download/build.
18. **CI: notebook validation + candidate transform smoke**
    (nbformat/py_compile; each engine-v18-*/transform.py applies
    cleanly to v17). Gate: CI green; failures name the dir.
19. **Upstream asks follow-up** (docs/UPSTREAM-ASKS.md): file or
    hand off P1 small asks (vector cast, advise_pages). Gate:
    issue links recorded; workaround removal criteria stated.
20. **Release candidate notes** for next engine/compiler/model
    bundle. Gate: hashes, gen_sha, bench table [machine+threads],
    notebook params match (rule 11).

## Queue hygiene recommendations

- Retire/merge duplicates: s69→s167, s99/s178→one row.
- Archive s96–s104 as overnight-run history (keep s177 only if a
  Colab proved build is actually scheduled).
- Keep gated rows (downloads, Qwen 3.5+, phone) visibly gated in
  their notes so claim scans don't recount them as available.
- Refill in batches of ~12–20 claimable tasks (above), not to a
  nominal 100: padding with gated/stale rows is what made 26 todo
  look healthier than 0 claimable. Re-audit when claimable ≤5.
- Every new row keeps the standing rule: bench/test gate in the
  title or note, machine+threads label on any number.
