# llm.rattle — agent coordination

Agents work this repo: Quill (Muse, overnight fix loop + Colab proved builds),
Claude Code (Jon's machine), commandcode (Jon's local agent), and Jewel
(Muse, joined 2026-12-27 via Quill handoff; branch jewel/<topic>).
The kanban Jon watches is a Muse Space; `.kanban/` in this repo is the
shared source of truth all agents write.

## Format (Beads/Gatewright-style JSONL)
- `.kanban/items.jsonl` — one subtask per line, current state:
  {"id":"s31","n":31,"title":"...","group":"Kernels (Todo)","status":"todo|doing|blocked|done","owner":"quill|claude|commandcode|jewel|unassigned","branch":null,"note":null,"updated":"ISO8601"}
- `.kanban/events.jsonl` — append-only audit: {"ts":...,"actor":"quill|claude|commandcode|jewel","event":"claim|progress|done|blocked","id":"s31","detail":"..."}
- `.gitattributes` sets merge=union on both, so parallel appends merge cleanly.
  For items.jsonl, last line per id wins when Quill syncs (append a new line
  for your task instead of editing in place if you hit a conflict).

## Rules
1. Claim before working: set owner + status=doing + branch, append claim event, commit+push.
2. Only edit rows you own. Quill owns s1-s30 (proof fixes) tonight; Claude Code
   picks from s31+ (kernels, loader, tokenizer, transformer, QA/bench).
3. Work on your own branch (claude/<topic>), merge to main when green.
4. Update your row + event on every status change; note = evidence (test count,
   bench number, log path), never just "done".
5. No weakened proof contracts, axioms, or holes to make builds pass.
6. Quill syncs .kanban -> Jon's kanban Space every 10 minutes until 07:00 IST
   2026-12-27, and writes its own updates back here.
7. Queue refill (Jon 2026-12-26 23:45 IST, expanded 2026-12-27 20:28
   IST): whenever the board drops to 10 or fewer todo rows, refill it
   so there are at least 100 tasks/subtasks todo. Check the count
   before starting work and after finishing each row; the moment
   todo <= 10, refill before picking up new work. If todo is above
   10, do nothing — this rule only fires at <= 10.
   - Board truth is `.kanban/items.jsonl` on main (last line per id
     wins), events append-only in `.kanban/events.jsonl`. Pull main
     first, count current statuses, append new rows with fresh ids
     continuing from the highest existing n (s323+ as of 2026-12-27),
     status todo, owner unassigned, and append a "refill" event.
     Push to main; never rewrite or delete existing lines, never
     edit other agents' claimed rows.
   - Only important, meaningful work, no busywork. North star:
     running Qwen models faster than ggml on comparable hardware.
     Every new row must plausibly move prefill/decode speed,
     correctness/proof coverage, or unblock one of those — if you
     can't say how in the row note, don't add it. Each refill task
     needs a measurable bench/test gate.
   - Derive rows from the measured gaps, not generic checklists:
     prefill matmat is the main gap (52.8% of ggml [VM t1]), decode
     logits Q6 second (75.1% decode), then kernel bandwidth,
     threading on unquota'd hardware, fusion, KV/attention,
     proved-crate coverage. Split big items into subtasks each
     completable and verifiable on their own (bench with
     machine/thread label, bit-identical gate, or proved build
     green).
   - No duplicates: check existing todo/doing/done titles first;
     don't re-add done work or rows already claimed by
     quill/claude/commandcode. Respect existing fences and gated
     rows (e.g. Qwen 3.5/3.8/4 downloads need Jon's authorisation —
     don't add rows that assume them).
   - Report each refill to Jon in one line: todo count before ->
     after, id range added, and the 3-5 themes they cover.
8. North star: run Qwen models FASTER than ggml on comparable hardware.
   Prioritize packed/repacked kernels, bandwidth, threading, fusion,
   and fair same-hardware ggml benchmarks (same CPU/threads/model/quant)
   over breadth. Scalar dequant baseline 2026-12-26: decode 1.39 tok/s,
   prefill 1.89 tok/s (VM 1 thread, Qwen3-0.6B Q4_K_M); ggml vec_dot
   ~11.4/13.8 GB/s Q4_K/Q6_K is the bar.
9. No google.com subdomains for Colab (Jon 23:41 IST): only
   *.prod.r.colab.dev runtime proxy + googleapis.com endpoints.
10. Arch params metadata-driven (Jon 23:38 IST): dims/layers/heads/rope/
    norms from GGUF; later Qwen 3.5/3.8/4 support is s105-s115.
    Qwen4 priority raised (Jon 2026-12-27 20:37 IST): s320 and s113-s115
    are in group "Qwen4 support (priority)" and come before other
    post-MVP Qwen rows; s320 (the Qwen3.5 hybrid layers Qwen4 reuses,
    added per Jon 20:48 IST) comes before s115. Jon OK'd downloading a
    real Qwen4 35B-A3B GGUF (2026-12-27 20:48 IST, size
    picked 20:52 IST, recorded on s114) in four quants: Q4_K_M,
    Q5_K_M, Q6_K and Q8_0 (Jon 20:58 IST "Support 4 major quants";
    Q5_K and Q8_0 kernels are s321/s322, same group); Qwen 3.5
    and 3.8 downloads still need his authorisation.
11. Colab bench notebook stays current (Jon 2026-12-27): keep
    `notebooks/llm-rattle-bench-colab.ipynb` up to date whenever the
    engine version, compiler pin, model, release assets, or bench
    method changes — update its parameters cell and the reference
    numbers in `notebooks/README.md` in the same PR, outputs cleared.
    Colab numbers are labelled [Colab tN] and never compared across
    machines; ggml ratios only from a same-session interleaved run.
12. Hypotheses before every experiment (Jon 2026-12-27): any bench,
    probe, perf spike or A/B run states its hypotheses in writing
    BEFORE it runs, then checks and reflects on them after.
    - Before: in the experiment's write-up (its dir `README.md`, or
      the probe/bench report), add `## Hypotheses` before the run,
      committed first when the write-up lives in this repo. Each
      line: the metric with machine+thread label, the expected number
      or direction (with a range or a pass/fail line), and why you
      expect it. Example: "tg A/A spread at
      [Runpod 8vCPU t4] ~2%, may exceed the 2% gate — decode is
      memory-bandwidth bound on a shared 96-core host."
    - After: add `## Hypotheses checked` to the same write-up, one row
      per hypothesis: predicted, measured (labelled), held / failed /
      inconclusive, and what it changes (next row, a gate, a fence, or
      a belief to drop). A failed hypothesis is a finding; never edit
      the Before section after results exist.
    - Kanban notes for experiment rows cite the write-up, and a row is
      not done until `## Hypotheses checked` is filled in.
13. Archive, don't fork forever (Jon 2026-12-28): an experiment is a
    branch + patch + bench dir against the shipped engine, not a new
    engine-dir fork. When a kanban row closes, its landed/rejected
    experiment dir moves to `archive/<dir>` (flat mirror, byte-identical
    `git mv`, evidence never stripped) in the same PR that closes the
    row; resurrect with one `git mv` back when a row needs it live.
    Before any archive move, run the three-part safety check and commit
    the manifest (`tools/archive_manifest.py`, keep-list
    `tools/archive_keep.json`, manifests in `archive/manifests/`):
    (1) mention-scan of docs/CI/STATUS/notebooks/proof docs/code
    outside the dir, (2) open kanban rows naming the dir block the move,
    (3) `sys.path` grep plus CodeGraph dependents — CodeGraph alone
    never suffices (blind to .rt/.sh/.md/kanban/sys.path imports), and
    every codegraph run sets `CODEGRAPH_TELEMETRY=0`. Kanban history is
    not rewritten; old paths resolve by prepending `archive/`.
14. Bench harness (Jon 2026-12-28, s689/s690): new bench experiments use
    `bench/harness/harness.py` with a committed `bench-manifest/1` JSON
    (pins, shapes, identity gates, promotion thresholds) — no new bespoke
    `run.py`. Evidence dirs stay in-repo; inventory + classification in
    `docs/BENCH-INVENTORY.md`. Result schema `bench-result/1` embeds the
    manifest; identity before speed; no cross-machine ratios. Labels
    carry host CPU (`[VM EPYC-9D64 t1]`, s717): cross-host and
    unknown-host (legacy) comparisons refused, `expect_host` pins a
    baseline manifest to its host — VM hosts migrate under one label
    (s695 pp parity fail). Parity bands are host-scoped manifest
    entries (`parity_bands`, s722: fair6 A/B pp 1.079±0.03
    [VM EPYC-9D64 t1]); pins record source sha + canonical build
    path + `.text` hash, never a bare full-binary sha (path-dependent,
    s721) — harness classifies exact/path-only/code-mismatch.
    `bench/harness/harness.py` is vendored bench-harness from
    agent-tools (1.0.0, s731 Phase 4): byte-identical copy, stamp in
    `bench/harness/VERSION`, procedure in `bench/harness/SYNC.md`;
    fix upstream and re-vendor, never edit the vendored copy.
