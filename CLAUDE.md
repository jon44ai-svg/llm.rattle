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
7. Queue refill (Jon 2026-12-26 23:45 IST): whenever subtasks-to-do drop
   to 10, refill to at least 100 todo. Only important meaningful work,
   no busywork. Each refill task needs a measurable bench/test gate.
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
11. Colab bench notebook stays current (Jon 2026-12-27): keep
    `notebooks/llm-rattle-bench-colab.ipynb` up to date whenever the
    engine version, compiler pin, model, release assets, or bench
    method changes — update its parameters cell and the reference
    numbers in `notebooks/README.md` in the same PR, outputs cleared.
    Colab numbers are labelled [Colab tN] and never compared across
    machines; ggml ratios only from a same-session interleaved run.
