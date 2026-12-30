# Qwen4 real-35B Paris runbook (wave 2, lane C prep)

Exact sequenced procedure for the first real-file Qwen4-35B-A3B
Q4_K_M load/Paris/bench (s684 ggml + candidate tier B), to run
**only after the parent/coordinator signals both shards
sha256-verified**. Written 2026-12-31 (wave 2) from read-only
inspection of this repo at base `c154777` (main `1c220dd`) plus the
local ggml b13368 prebuilt trees. No real file was loaded to write
this; every item that could not be verified from files present is
marked **UNVERIFIED** with how to verify it at run time. No flag in
this doc is invented: each is cited to a file that documents it.

Fences that stay in force during the run: shipped
`engine-v20-residue` untouched, no notebook changes (CLAUDE rule 11
does not fire: shipped engine/compiler/model/bench method unchanged,
same reasoning as s442), no downloads/HF/spend, no promotion claim,
no speed claim beyond the labelled numbers actually measured.

## Verified ground truth this runbook stands on

- Files (s442 table, `models-later-qwen/README.md`): ggml-org
  `Qwen4-35B-A3B-GGUF` Q4_K_M split, total 32,897,838,496 B, in
  `~/workspace/models/`:
  - `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` 10,948,032 B,
    sha256 `3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c`
    (already verified, header-only shard, 0 tensors, full metadata
    + tokenizer)
  - `Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf` 27,989,660,224 B,
    sha256 `5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634`
  - `Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf` 4,897,230,240 B,
    sha256 `70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7`
  - Manifest `c51f43fd87d9eb68` (Jon B1 resume 2026-12-31 00:39 IST,
    shards 2+3 only; Qwen3.8 queue stays disabled).
- Geometry (s442/s683, `docs/qwen4-support-plan.md`): arch
  `qwen4exp`, 40 layers (30 gated-delta-net + 10 full, interval 4),
  hidden 2048, heads 16/2 head_dim 256, experts 256/used 8,
  expert_ffn 512 + shared 512, hc_count 4 / low_rank 256, indexer
  4x128 top_k 2048 compress 4, PLE on blk.1 only (ngram 3,
  heads_per_ngram 8, 16 hash rows/token, dim 128, IQ4_NL table
  [128, 160003584] = 11.52 GB), vocab 248320 untied Q8_0
  embd+output, ctx 1,048,576, 882 tensors, histogram F32 324 /
  Q8_0 304 / BF16 133 / Q4_K 120 / IQ4_NL 1. Tokenizer pre `qwen4`,
  eos 248046 (s442 header dump; note s442 also records an
  `eos 248044` metadata key in one list — resolve from the actual
  dump in step 0, do not guess).
- Byte math (plan doc): expert pool 18.12 GB, routed traffic
  566 MB/token, PLE traffic ~1.2 KB/token gathered, output head
  540 MB/token, shared experts 134 MB/token, active ~1.7-1.9
  GB/token, resident set excl. PLE + token_embd rows ~2.7 GB.
  VM shelf scenario in plan: expert cache ~2.5 GB => f ~0.14,
  miss traffic ~488 MB/token.
- ggml b13368 binaries present on this VM in two identical-looking
  trees (verify which one the coordinator wants; both list the same
  binaries, dated 2026-12-16):
  `~/workspace/llm-test-vm/llama-b13368/llama-b13368/` (used by
  `bench-fair6/run.py` and `quality-kl-residue-s685/harness.py`) and
  `~/workspace/tools/llama.cpp-prebuilt/llama-b13368/` (used by
  `qwen4-synth-gate/check.py`). Binaries present in both:
  `llama-bench`, `llama-cli`, `llama-completion`, `llama-perplexity`,
  `llama-server`, `llama-tokenize`. Source clone for flag docs:
  `~/workspace/llama.cpp-b13368/` (`tools/completion/README.md`,
  `tools/llama-bench/README.md`, `tools/tokenize/tokenize.cpp`).
  b13368 loads/runs synthetic qwen4exp (s727: 1.2.0-dev, commit
  `7b923e60a`, 145 qwen4exp strings) — real-file load is **not**
  yet proven; that is s684.
- Chat template matters (s442, Qwen3.5-0.8B): llama-completion
  chat temp 0 answered "Paris"; raw completion continued base-style
  with no Paris in 16 tokens. Never judge Paris from a raw prompt.
- Candidate today (`engine-qwen4/README.md`, s726): synthetic scale
  only, CLI `engine_qwen4 <gguf> <token_csv> <gen_count>
  [--prefill]`, output `config/step/vals logits/gen/checksum/done`
  lines, **rejects split GGUF** (`split.count > 1`), dequantises on
  load into an f32 arena under a synthetic element cap, token ids
  in/out (no tokenizer encode). It cannot run the real file as-is;
  lane B (s735 residency + s734 dispatch wiring, claimed wave 2)
  must land first. Its real-file CLI is therefore **UNVERIFIED**
  until lane B merges — step 3 is a template to fill from lane B's
  README/`--help`, not a command to run blind.
- Tokenizer assets: `tokenizer/encode/` is a qwen2-pre BPE encoder
  validated at Qwen3 vocab 151,936 (`tokenizer/real/README.md`);
  there is **no verified qwen4-pre / vocab-248320 encode asset in
  this tree** (s545 "Qwen4 tokenizer candidate" is board-done from
  wave 31 but no qwen4 tokenizer dir exists under `tokenizer/`).
  Prompt token ids for the candidate must therefore come from ggml
  (`llama-tokenize`, step 3) or from lane B if it ships encode —
  **UNVERIFIED**, verify at run time.
- Bench conventions: `flock /tmp/llm-rattle-bench.lock` (s442 H8,
  s684 row), t1 pinned `taskset -c 3` (bench-fair6, s685 harness),
  host-CPU label `[VM <host> t1]` (CLAUDE rule 14, s717; cross-host
  comparison refused), hypotheses before/after (CLAUDE rule 12).

## 0. Preconditions (all must pass before any load)

Run in one shell; keep it for the whole session so `$EVID` and the
lock discipline stay consistent. Evidence dir name is a proposal —
coordinator may rename, but pick one and use it everywhere.

```sh
cd ~/workspace/llm-rattle   # coordinator's canonical checkout; UNVERIFIED path per worktree, confirm pwd + branch first
git rev-parse --short HEAD; git status --short --branch
EVID=qwen4-paris-s684; mkdir -p "$EVID"
LL=~/workspace/llm-test-vm/llama-b13368/llama-b13368
M=~/workspace/models
S1=$M/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
S2=$M/Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf
S3=$M/Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf
date -Is; grep -m1 'model name' /proc/cpuinfo; nproc; taskset -pc $$
grep -E 'MemTotal|MemAvailable|SwapTotal|SwapFree' /proc/meminfo
cat /proc/loadavg; df -h ~/workspace /tmp
ls -l "$S1" "$S2" "$S3"   # must be final names, no .part/.chunks in play
```

0.1 **Sha signal + independent verify.** Do not start on "download
finished" alone: parent signal must name manifest
`c51f43fd87d9eb68` and both shard sha256s. Then verify locally
(~5-20 min for 32.9 GB per plan; this also warms nothing useful —
it evicts page cache, so do it before the RAM gate, not after):

```sh
cd "$M" && sha256sum Qwen4-35B-A3B-Q4_K_M-0000{1,2,3}-of-00003.gguf \
  | tee "$OLDPWD/$EVID/sha256.txt"
# expect exactly the three hashes in "Verified ground truth" above
stat -c '%n %s' "$S1" "$S2" "$S3"
# expect 10948032 / 27989660224 / 4897230240
```

Any mismatch: stop, record, do not load, do not re-download without
Jon/coordinator word (HF approval rules). s442 stays blocked.

0.2 **Header/chat-template dump (header-only, RAM-light).**
`models-later-qwen/dump_gguf.py` reads headers via mmap and never
materialises weights (verified in its docstring):

```sh
python3 models-later-qwen/dump_gguf.py "$S1" "$S2" "$S3" > "$EVID/header-dump.json"
python3 - <<'EOF'
import json
d = json.load(open("qwen4-paris-s684/header-dump.json"))
for s in d:
    print(s["path"], s["tensor_count"], s["type_histogram"])
md = d[0]["metadata"]
for k in sorted(md):
    if k.startswith(("general.", "qwen4exp.", "tokenizer.")):
        v = str(md[k]); print(k, "=", v[:300])
EOF
```

Confirm: arch `qwen4exp`, split.count 3, split.tensors.count 882,
tensor counts summing to 882, histogram F32 324/Q8_0 304/BF16 133/
Q4_K 120/IQ4_NL 1, vocab 248320, and — **UNVERIFIED until this
dump** — whether `tokenizer.chat_template` is present and what
`tokenizer.ggml.eos_token_id` / bos / pre actually are. If no chat
template in metadata, Paris must use an explicit template
(`--chat-template chatml` is a documented built-in name in
`tools/completion/README.md`) and that substitution is recorded as
a deviation, not silently assumed equivalent.

0.3 **Quiesce + lock + RAM gate.** No concurrent benches, no
download running, no sibling heavy workers. Coordinator confirms
in words; then check, don't trust:

```sh
ps aux --sort=-%mem | head -20
cat /proc/loadavg
grep MemAvailable /proc/meminfo
```

Gates (record actuals in `$EVID/preconditions.txt` either way):
- ggml Paris/bench: MemAvailable >= 4 GiB before starting.
  Rationale: resident dense ~2.7 GB + KV/state at ctx 512 +
  page-cache working set for expert misses; s442 H8 judged
  ~1-2 GiB available unsafe beside siblings. **UNVERIFIED** as a
  sufficient bound — it is a stop line, not a safety proof.
- Candidate shelf run: MemAvailable >= 5.5 GiB (resident ~2.7 GB
  + expert cache ~2.5 GB + state/activations; plan byte math).
  Lane B's stated RAM budget supersedes this if it differs —
  **UNVERIFIED** until lane B lands.
- Disk: >= 5 GiB free outside the model (logs, logits dumps;
  full-vocab text dumps are ~250 MB per 46-position run, step 4).
- loadavg 1m < 2 for bench numbers to be quotable at all; Paris
  correctness may run contended but must be labelled contended.

If a gate fails: wait/quiesce and retry once; if it still fails,
record the exact MemAvailable/loadavg and stop — an honest
"RAM gate did not open" is a valid s684 outcome (row text says
record OOM/thrash honestly; never OOM-kill sibling workers to
force it).

Every load/bench command below runs under the bench lock, one at a
time, t1 pinned. `taskset -c 3` is the repo convention; **verify
cpu3 is in the affinity mask** (`taskset -pc $$` above) — VM
topology migrates (s695/s717). If cpu3 is absent, pin the last CPU
in the mask and record the substitution in every label.

```sh
flock /tmp/llm-rattle-bench.lock <command...>   # shape used below
```

0.4 **Host label capture.** Record `model name` from 0.0 plus
`$LL/llama-cli --version` output (flag documented in
`tools/completion/README.md`; s727 probe used it) into
`$EVID/preconditions.txt`. Every number reported from this run is
labelled `[VM <host-model> t1]`; no comparison to numbers from a
different host, ever (rule 14).

0.5 **Fill in §6 hypotheses and commit them before §2.** Rule 12:
hypotheses committed first when the write-up lives in this repo.
Evidence write-up: `$EVID/README.md` with `## Hypotheses` from the
§6 template, committed on the run branch before the first load.

## 1. Board updates (coordinator only; this lane does not edit .kanban)

Exact rows as they stand at base `c154777` (`.kanban/items.jsonl`,
last line per id wins; append new lines, never rewrite; append
matching events to `.kanban/events.jsonl` per CLAUDE.md format):

- s442 "Qwen4 35B-A3B Q4_K_M download and validate", group
  "Qwen4 support (priority)", status blocked, owner quill, branch
  `quill/s442-qwen4`. Unblock text on the row: sha256 shard2/3 then
  s684.
- s729 "Qwen4 real 35B Paris: Jon decision resume VM download vs
  remote RAM", status blocked, owner quill, branch null. Note:
  Jon chose B1 2026-12-31 00:39 IST, blocked only on sha signal;
  then s442 closes, s684 + candidate claimable.
- s684 "Qwen4 ggml load/Paris/bench after shard sha256 verify
  (RAM gate)", status todo, owner unassigned, branch null. Gate:
  MemAvailable + flock, ggml b13368 load exact error or Paris +
  pp128/gen128 [VM t1], record OOM/thrash honestly.
- s733 (Qwen4 QSA) / s734 / s735: claimed wave 2, branch
  `quill/qwen4-w2-s733-s735`. **Warning:** id s733 is also used by
  an older blocked bench-harness phase-5 row; the Qwen4 s733 line
  is later and wins. Coordinator: renumber one of them before
  appending further s733 updates, or the board sync will shadow
  the other row.

Transitions, in order, as JSONL append templates (`<...>` filled at
run time; keep title/group/owner/branch fields identical to the
row's current last line unless claiming):

1. On sha signal + §0.1 verify pass:
   - s442 blocked -> done, note template:
     `DONE download+validate: manifest c51f43fd87d9eb68 shards 2+3 sha256 5adee87d..a0634 / 70d8ede7..f5e7 verified <date IST> (shard1 3541f3a4 earlier), sizes 10948032/27989660224/4897230240 exact, header dump qwen4-paris-s684/header-dump.json arch qwen4exp 882 tensors histogram F32 324/Q8_0 304/BF16 133/Q4_K 120/IQ4_NL 1; load/Paris is s684, candidate tier B s729/s735.`
   - s729 blocked -> doing (claim, branch = run branch), note:
     `CLAIMED <date IST>: sha signal received, s442 closed; sequencing s684 ggml Paris/bench then candidate Paris via s735 residency; hypotheses qwen4-paris-s684/README.md committed before load; flock + MemAvailable gates per docs/qwen4-paris-runbook.md.`
   - s684 todo -> doing (claim, owner quill, branch = run branch),
     note: `CLAIMED <date IST>: hypotheses qwen4-paris-s684/README.md before load; ggml b13368 chat Paris temp0 ctx512 t1 flock, --no-repack -lm mmap -lzm on; pp128/tg128 r1; RAM gate MemAvailable>=4GiB or honest stop.`
2. After §2: s684 doing -> done **only if** its gate is met as
   written (load exact error recorded, OR Paris + pp128/gen128).
   Note template:
   `DONE [VM <host> t1]: ggml b13368 load <ok|exact error>, chat Paris <PASS "Paris..."|FAIL verbatim>, pp128 <x> tg128 <y> tok/s r1 (or NOT RUN: <reason>), MemAvailable before <n>GiB, peak RSS <n>, wall <min>, thrash/OOM <none|detail>; evidence qwen4-paris-s684/. No speed claim beyond labelled r1.`
   If the RAM gate never opened or the run was killed for thrash,
   s684 stays doing/blocked with that exact note — not done.
3. After §3/§4: s729 doing -> done only on candidate Paris correct
   greedy + logits diff reported (plan tier-B success line); else
   stays doing/blocked naming first divergence or blocker. Note
   template:
   `DONE tier-B Paris [VM <host> t1]: candidate greedy <ids/text>, Paris <PASS|FAIL>, residency hit <x> miss <y>MB/token, wall <min> (<s>/token), logits vs ggml KL mean <x> argmax <n/n> max|dlogprob| <x>, QSA caveat s733 <state>; evidence qwen4-paris-s684/. Synthetic!=real caveat retired for Paris only; no bench/promotion claim (s730).`
4. s730 (paired bench) stays todo until s729 done; s733/s734/s735
   close on their own lane gates, not on Paris.

## 2. s684 — ggml load / Paris / bench

Flag provenance (`~/workspace/llama.cpp-b13368/tools/completion/README.md`
unless stated): `-m`, `-t`, `-c` (default 0 = loaded from model —
**must override**: model ctx is 1,048,576, KV/state allocation at
full ctx on 7.8 GiB is the first OOM trap), `-n`, `--temp`,
`-ngl`, `--offline`, `--no-warmup` (warmup default enabled; an
empty warmup run still loads/touches weights — disable it),
`--jinja`, `--single-turn`, `-p`, `-sys`, `--verbose-prompt`,
`-rea/--reasoning [on|off|auto]`, `--chat-template`,
`--repack/--no-repack` (default enabled — repacking Q4_K experts
allocates a second copy; on this VM that is RAM the run does not
have, disable it), `-lm/--load-mode mmap`, `-lzm/--lazy-mode on`
(on-demand row reads for per-layer embeddings, requires mmap;
`auto` already does this for tensors > 4 GiB, PLE is 11.52 GB —
set `on` explicitly so the log proves it), `-fit/--fit [on|off]`
(default on: may silently adjust unset args to fit device memory —
set `off` so ctx/threads are exactly what is written here; if
`--fit off` errors on this build, record and retry without it as a
labelled deviation). Bench flags (`tools/llama-bench/README.md`):
`-p/-n/-r/-t/-ngl/-o json/--no-warmup/--repack <0|1>` (note: bench
takes `--repack 0`, completion takes `--no-repack` — do not mix),
`-lm`, `-lzm`.

**UNVERIFIED:** split-shard auto-discovery. llama.cpp normally
finds `-00002/-00003` siblings from the `-00001` path, but s442
never loaded this file. Primary commands pass only shard 1;
**check the load log** for all 3 shards / 882 tensors / model size
~32.9 GB before believing any output. If it loads shard 1 alone or
errors on missing tensors, completion/server fallback is the
documented `--shard FNAME,...` extra-shards flag
(`--ple, --shard` in completion README) — **UNVERIFIED** whether
combining it with auto-discovery double-loads; try it only after
the plain form fails, and record which form worked.
`llama-bench` shard support is **UNVERIFIED** (no `--shard` in its
README syntax): verify at run time with
`$LL/llama-bench --help | grep -i shard` before the bench; if
absent and auto-discovery failed for completion, bench is blocked
— record that, do not invent a flag.

2.1 **Paris (chat, temp 0).** Expected wall: prompt ~30 tokens
prefill touches ~60% of the expert pool (~11 GB of reads) plus
~16 decode tokens at ~1.0 GB/token streamed (miss+head) plus t1
compute on ~3B active params/token. Estimate **2-10 min** if disk
and page cache behave; **UNVERIFIED** (VM disk bandwidth for this
access pattern has never been measured — that measurement is part
of this run). Timeout 30 min.

```sh
flock /tmp/llm-rattle-bench.lock timeout --signal=TERM 1800 \
  /usr/bin/time -v taskset -c 3 "$LL/llama-completion" \
  -m "$S1" -t 1 -ngl 0 -c 512 -n 32 --temp 0 \
  --offline --no-warmup --no-repack -lm mmap -lzm on --fit off \
  --jinja --single-turn --reasoning off --verbose-prompt \
  -p "What is the capital of France?" \
  > "$EVID/ggml-paris.log" 2>&1; echo "rc=$?"
grep -E 'Paris|model|shard|tensor|load|error|failed' "$EVID/ggml-paris.log" | head -40
```

Notes: `--reasoning off` is to stop a thinking template eating
the 32-token budget before answering; **UNVERIFIED** for this
model's template — if it errors or the rendered prompt in the log
looks wrong, retry without it and with `-n 128`, labelled as
attempt 2. If `--jinja` fails (no/incompatible template), retry
with `--chat-template chatml` (documented built-in) and record.
Pass = generated text contains "Paris" as the answer (record
verbatim output + generated token count + wall + peak RSS from
`/usr/bin/time -v`; verify `/usr/bin/time` exists first with
`command -v /usr/bin/time`, else drop it and sample RSS via the
monitor in 2.3 — **UNVERIFIED** presence).

Also capture the exact rendered prompt from `--verbose-prompt`
output into `$EVID/prompt-rendered.txt`; §3/§4 must use the
identical token ids, not a retyped approximation.

2.2 **Bench pp128/tg128 t1, r1.** Only after Paris loads (a bench
on a model that cannot load is noise). `-r 1` because each
repetition re-streams gigabytes; this is a first honest number,
not a paired claim (that is s730). Expected wall **5-30 min**
(pp128 touches ~all experts ~18 GB read + compute; tg128 streams
~128 GB at miss+head ~1.0 GB/token before cache reuse).
**UNVERIFIED** estimate, same disk caveat. Timeout 60 min.
Warmup off (bench `--no-warmup` documented; a warmup pp/tg would
double the streaming).

```sh
$LL/llama-bench --help | grep -iE 'shard|repack|lazy'   # verify flags on this binary first
flock /tmp/llm-rattle-bench.lock timeout --signal=TERM 3600 \
  /usr/bin/time -v taskset -c 3 "$LL/llama-bench" \
  -m "$S1" -p 128 -n 128 -r 1 -t 1 -ngl 0 \
  --no-warmup --repack 0 -lm mmap -lzm on -o json \
  > "$EVID/ggml-bench.json" 2> "$EVID/ggml-bench.log"; echo "rc=$?"
cat "$EVID/ggml-bench.json"
```

Report pp128/tg128 tok/s with label `[VM <host> t1]`, loadavg
before/after, MemAvailable before/after, peak RSS, and whether
page cache was cold (first load after sha verify = cold-ish) or
warm (bench after Paris in same session = partially warm). Never
compare these absolutes to another host/machine or to the
candidate shelf numbers as a ratio claim — s730 owns pairing.

2.3 **RAM/OOM/thrash honest recording + kill criteria.** In a
second shell during 2.1/2.2 (or backgrounded before), sample:

```sh
while :; do
  printf '%s ' "$(date -Is)"
  grep -E 'MemAvailable|SwapFree' /proc/meminfo | tr '\n' ' '
  cat /proc/loadavg
  sleep 10
done >> "$EVID/monitor.log"
```

Kill the run (TERM, then KILL after 60 s) and record as
thrash-killed, not as a model failure, if any of: MemAvailable
< 300 MiB sustained > 60 s; SwapFree dropping steadily (swap
thrash); no new output token / no bench progress for 10 min while
disk is saturated; loadavg 1m > 8 from page-cache reclaim
pressure. OOM-kill of the ggml process itself (rc 137, dmesg
line if readable): record exact rc + last log lines + peak RSS;
do not retry with bigger ctx/threads/repack on. One retry is
allowed only with a strictly smaller footprint (e.g. `-c 256`,
`-n 16`) and labelled attempt 2 with its own hypotheses note.

## 3. Candidate Paris via residency shelf (lane B dependent)

Precondition: s735 residency loader + s734 dispatch wiring merged
and their gate green on sparse/synthetic inventory. **Everything
in this section marked TBD-verify-at-run must be filled from lane
B's merged README/`--help` before running** — at wave-2 prep time
the candidate rejects split GGUF and has no shelf, so no exact
real-file command exists yet. Do not improvise flags.

3.1 **Prompt token ids (vocab 248320).** No verified in-repo qwen4
encoder (see ground truth). Use ggml as the tokenizer of record
for this run; `llama-tokenize` usage `-m model -p "text" --ids`
is verified in `tools/tokenize/tokenize.cpp` print_usage
(`--stdin`, `--show-count`, `-f` also documented there):

```sh
flock /tmp/llm-rattle-bench.lock "$LL/llama-tokenize" \
  -m "$S1" -f "$EVID/prompt-rendered.txt" --ids \
  > "$EVID/prompt-ids.txt" 2> "$EVID/tokenize.log"; echo "rc=$?"
cat "$EVID/prompt-ids.txt"
```

**UNVERIFIED:** whether llama-tokenize accepts shard 1 alone
(tokenizer metadata lives there; tensor data does not) and its
exact `--ids` output format on this build. Verify both on the
small Qwen3.5-0.8B file / synthetic fixture first if unsure, and
cross-check id count + first/last ids against the ggml Paris log.
If lane B ships its own encode, diff its ids against these —
mismatch stops the run (tokenizer divergence, §5). Decode check:
candidate gen ids decoded via ggml tokenizer must read "Paris...";
candidate-side decode at 248320 is likewise **UNVERIFIED**
(`tokenizer/decode/` is Qwen3-scale).

3.2 **Candidate command template (fill TBDs from lane B docs).**

```sh
# TBD-verify-at-run: binary path, shelf/cache-size flag, stats flag,
# checkpoint/resume flags, heartbeat/verbosity flag — copy exact
# spellings from lane B README + `<bin> --help` output saved to
# $EVID/candidate-help.txt BEFORE running.
flock /tmp/llm-rattle-bench.lock timeout --signal=TERM 7200 \
  /usr/bin/time -v taskset -c 3 <RESIDENCY_BIN> \
  "$S1" <prompt_token_csv> 16 <SHELF_FLAGS_TBD> \
  > "$EVID/candidate-paris.log" 2>&1; echo "rc=$?"
```

If lane B keeps the s726 CLI shape, this is
`engine-qwen4/engine_qwen4 "$S1" <csv> 16 [--prefill]` plus shelf
flags — **UNVERIFIED**, and `--prefill` (layer-major prompt
scheduling, bitwise-equal on synthetic) is preferred for the
prompt if lane B supports it on the shelf, because per-layer
expert reuse across prompt tokens is the only way prompt cost
stays sane; record which mode ran. Build first if needed via the
lane's documented build (s726 precedent: `bash engine-qwen4/build.sh`,
threads <= 2, compiler path fixed in that script — **UNVERIFIED**
whether lane B changes it; do not edit engine-qwen4/ in this run).

3.3 **Heartbeat + minutes/token expectations.** Required visible
progress (no silent disk-bound run, plan tier-B line): per-token
or per-layer heartbeat with elapsed, residency hit rate and
miss MB/token printed by the candidate (s735 gate). If lane B
prints none, wrap with the §2.3 monitor + `tail -f` timestamps
and record the absence as a finding. Byte-math estimate:
miss ~488 MB/token + head 540 MB/token streamed = ~1.03 GB/token
from disk before cache reuse, plus t1 compute. Minutes/token =
1.03 / disk_GB_per_s / 60 + compute_s_per_token / 60. At an
**UNVERIFIED** assumed 0.5-2 GB/s effective disk that is
0.5-2 s/token disk alone; scalar-ish candidate compute could
dominate at several s/token. Budget: prompt (~30 tokens, less if
layer-major reuse works) + 16 gen = **5-30 min wall**; timeout
120 min in the template above. Report measured s/token split
prompt vs decode, hit rate, miss MB/token — never a tok/s speed
claim vs ggml from this (s730).

3.4 **Checkpoint/resume: TBD-verify-at-run.** Unknown whether
lane B provides state snapshot/resume for the real path (s726
synthetic trunk has state snapshot/restore in scope per plan
tier A; residency checkpointing is not documented at prep time).
If provided: checkpoint after prompt prefill, verify resume
reproduces the same next-token argmax before trusting it for
§4 position sweeps. If not provided: every §4 position costs a
full prompt run — budget accordingly and say so.

Kill criteria: same RAM/thrash lines as §2.3, plus no heartbeat
progress for 15 min, or residency stats showing miss traffic
>> 488 MB/token sustained (shelf not caching — record, kill,
§5). Peak RSS must stay inside lane B's stated budget; exceeding
it is a finding even if Paris passes.

## 4. Logits/KL diff vs ggml on the shared prompt

Goal: same prompt ids, same positions, comparable distributions.
Precedent harness shape: `quality-kl-residue-s685/harness.py`
(ggml via llama-server `/completion` with raw token-id prompt,
`n_probs` = full vocab, temperature 0, `cache_prompt: false`;
ours via full-logits dump; KL both directions, top1 flips,
top-20 overlap, max logprob diff). Qwen4 substitutions: vocab
248320, ctx 512, shelf/mmap flags from §2, positions = Paris
prompt+gen only (each ggml position re-streams the model —
position count is a budget decision, not a default).

4.1 **QSA caveat first (s733).** Synthetic gate: llama.cpp greedy
agrees with s115 reference until QSA top-k selection binds
(7/16, 6/16), dense variant 15/16 — selection semantics diverge
somewhere (pooled key / rope position / top-k+tail). At Paris
length (~46 tokens, compress 4 => ~12 blocks vs keep
top_k/ratio = 512 blocks per s115 semantics) selection should
not bind, so a Paris-length diff is **not** expected to be
contaminated by s733. That unit reading (top_k 2048 = kept
tokens, /ratio = kept blocks) is s115's — **UNVERIFIED** against
llama.cpp until s733 resolves it. Therefore: trust the Paris diff
for HC/delta-net/PLE/MoE/head semantics; do **not** extend any
logits-agreement claim to ctx > ~2048 tokens until s733 closes,
and if Paris-length logits diverge, QSA is low on the suspect
list but not exonerated.

4.2 **ggml logits via server.** Server flags `-m/-c/-t/--port/
--host` and `/health` + `/completion` body shape verified in
s685 harness; `--no-warmup` + raw-id prompt + `return_tokens`
verified in `qwen4-synth-gate/check.py`. Shelf flags
(`--no-repack -lm mmap -lzm on --fit off`) are common params from
completion README — **UNVERIFIED** that llama-server accepts all
of them; check `$LL/llama-server --help` first and record any
dropped flag. `--shard` for server likewise **UNVERIFIED**.

```sh
flock /tmp/llm-rattle-bench.lock taskset -c 3 "$LL/llama-server" \
  -m "$S1" -c 512 -t 1 -ngl 0 --offline --no-warmup \
  --no-repack -lm mmap -lzm on --fit off \
  --host 127.0.0.1 --port 18299 \
  > "$EVID/ggml-server.log" 2>&1 &
# wait for /health {"status":"ok"} (s685 pattern), then ONE request:
python3 - <<'EOF'
import json, urllib.request
ids = [int(x) for x in open("qwen4-paris-s684/prompt-ids.txt").read().replace(",", " ").split()]
body = json.dumps({"prompt": ids, "n_predict": 16, "n_probs": 248320,
                   "temperature": 0, "cache_prompt": False,
                   "return_tokens": True}).encode()
req = urllib.request.Request("http://127.0.0.1:18299/completion",
                             body, {"Content-Type": "application/json"})
resp = json.load(urllib.request.urlopen(req, timeout=3600))
json.dump(resp, open("qwen4-paris-s684/ggml-logprobs.json", "w"))
print(resp.get("tokens"))
EOF
# then terminate the server; verify no llama-server left running
```

**UNVERIFIED:** that one multi-token request returns
`completion_probabilities` for every generated position with
full 248320 `top_logprobs` each (s685 proved the n_predict=1
shape at vocab 151936). Verify the shape first on the synthetic
fixture or Qwen3.5-0.8B (cheap) before the real run; if only the
first position comes back, fall back to s685 per-position
requests for at most 3-5 selected positions and budget each at
Paris cost. Apples-to-apples arm: repeat with
`-ctk f32 -ctv f32 --flash-attn off` (s685 GGML f32kv_faoff arm,
flags documented in completion README) if time/RAM allow — that
pairing, not ggml-default, is the tightest tolerance reference.
Note the server holds the model resident-ish for its lifetime:
run it alone under the lock, kill it before §3/§4 candidate work.

4.3 **Candidate logits.** s726 protocol `vals logits <pos> <idx>
<logit>` lines cover full vocab per position on synthetic
(check.py asserts coverage). At vocab 248320 x ~46 positions that
is ~11.4M lines / ~250 MB text — acceptable once, not per
iteration. **UNVERIFIED** whether lane B keeps full `vals` output
on the real path or adds a top-k/score dump; use whatever lane B
documents, but the diff needs either full logits or at minimum
top-100 + argmax + logsumexp per position to compute KL honestly
(top-k-only without logsumexp cannot give exact KL — label any
truncated KL as such, never as exact).

4.4 **Compare + tolerance.** Align by position and token id;
candidate logits -> logprobs via logsumexp (s685 `ours()` shape);
ggml `top_logprobs` are already logprobs. Report per position and
mean: KL(ggml||cand), KL(cand||ggml), top1 agreement/flips,
top-20 overlap, max|dlogprob|, argmax ids both sides, first
diverging position. Pre-registered reading (fill exact numbers
in §6 before running): synthetic gate tolerance was
max|dlogit| <= 1e-3 (s727) and candidate-vs-oracle 9.6e-6 — real
file adds Q8_0/Q4_K dequant (exact both sides in principle),
ggml f16-KV/FA defaults, and 40-layer f32 accumulation, so expect
looser. Dense precedent KL(ggml-default||ours) mean 0.0501,
f32KV+FAoff 0.0302 (s685, Qwen3-0.6B). Sanity band for Paris:
argmax exact at first generated token and KL mean <= ~0.05 vs
ggml-default (tighter vs f32KV+FAoff) = semantics plausibly
right; KL >> 0.1 or first-token argmax flip = divergence hunt
(§5), not a tolerance to loosen after the fact.

4.5 **First-divergence-by-layer procedure.** Neither side
currently dumps per-layer activations on the real path
(**UNVERIFIED** for lane B; ggml server dumps final logits only).
Procedure in order: (1) bisect by position — shortest prompt
prefix whose next-token logits already diverge (each probe costs
a prompt run; use checkpoint/resume if §3.4 provides it);
(2) bisect by component on synthetic — reproduce on
qwen4-synth-gate fixture variants (`--no-ple`, `--dense-qsa`,
merged/separate; engine-qwen4 README) where oracle logits exist;
(3) check the cheap suspects first: prompt ids identical, eos/
special handling, PLE hash rows for the exact prompt, router
top-8 sets per layer if lane B logs them, HC norm flat [8192]
layout, separate gate/up expert order; (4) only then add
per-layer dump instrumentation as a new board row (candidate
side) and/or a ggml-side debug build — that is new work with its
own hypotheses, not an in-run improvisation. Record first
diverging position + component named, or "not named within
budget" — plan tier-B kill line.

## 5. Failure tree

- **Sha mismatch / missing shard:** stop at §0.1. No load, no
  re-download without Jon word. s442/s729 stay blocked, note exact
  hash/size observed.
- **RAM gate never opens:** record MemAvailable/loadavg/ps
  evidence, s684 stays doing/blocked. Next step is coordinator
  quiescing siblings or Jon choosing remote RAM (plan B2, needs
  spend cap) — not forcing the load.
- **ggml load error:** record exact stderr verbatim (arch,
  tensor, shard, allocation). Check in order: shard discovery
  (§2 `--shard` fallback), ctx override present, `--no-repack`
  present, lazy mode on. A named ggml refusal is a valid s684
  outcome; candidate work does not depend on ggml loading, but
  §4 diff does — without ggml logits, candidate Paris is
  correctness-by-eye only and must be labelled that way.
- **OOM / thrash kill:** §2.3 criteria; record rc, peak RSS,
  monitor log tail. One smaller-footprint retry max, labelled.
  Repeated OOM at ctx 256/n16 = VM shelf route not viable as
  configured; escalate B2 decision to Jon with the numbers.
- **ggml Paris wrong / no Paris:** first suspect prompt/template
  (raw vs chat, s442 lesson), then reasoning eating budget, then
  template substitution deviation, then sampler (temp must be 0).
  Record verbatim output. Do not conclude model broken from one
  template form; do not conclude candidate broken by comparison
  until ggml Paris is established.
- **Candidate Paris wrong, ggml right:** diff prompt ids first
  (§3.1), then §4.4 first-divergence position, then §4.5. Wrong
  first token = prompt/PLE/embedding/early-layer suspect; right
  start then drift = state (delta-net/QSA/PLE conv) suspect.
- **Logits diverge, Paris text right:** still a finding; report
  KL/flips honestly, hunt per §4.5 within budget, do not claim
  tier-B success on text alone if KL is far outside the §4.4 band.
- **Shelf stats absent / miss traffic >> plan:** record, kill if
  thrashing; s735 gate failure, not a Paris failure. No silent
  disk-bound claim either way.
- **Stop conditions (any):** sha mismatch; MemAvailable gate
  failure after one quiesce retry; two OOM/thrash kills; first
  divergence not named within the tier-B budget the coordinator
  set from plan (common 630-1930 agent-min, divergence hunt
  240-900); any need for download/spend/promotion — all escalate
  to Jon/coordinator with evidence, none are decided in-run.

## 6. Hypotheses template (fill + commit before §2, rule 12)

Copy into `$EVID/README.md`, replace every `<...>`, commit, then
run. After: add `## Hypotheses checked`, one row per hypothesis
(predicted / measured labelled / held-failed-inconclusive / what
it changes). Never edit the Before section after results exist.
Row is not done until Hypotheses checked is filled (rule 12).

```markdown
## Hypotheses

Written <date/time IST> BEFORE any real-file load. Machine label
[VM <host-model> t1], taskset -c <cpu>, flock bench lock.
Model ggml-org Qwen4-35B-A3B Q4_K_M split sha256 shard2
5adee87d..a0634 shard3 70d8ede7..f5e7 manifest c51f43fd87d9eb68.

- H1 (ggml load): b13368 loads the 3-shard split with -c 512
  --no-repack -lm mmap -lzm on within MemAvailable <n>GiB, peak
  RSS <range>GiB, load wall <range>min. Why: synthetic qwen4exp
  loads (s727), PLE lazy row reads keep 11.52GB off resident set;
  risk is split discovery / repack / ctx allocation.
- H2 (ggml Paris): chat temp0 answers Paris within 32 tokens,
  wall <range>min. Why: Qwen3.5-0.8B chat Paris precedent (s442);
  raw completion expected to fail and is not the test.
- H3 (ggml bench): pp128 <range> tok/s, tg128 <range> tok/s
  [VM <host> t1] r1. Why: active 1.7-1.9GB/token, miss+head
  ~1.0GB/token streamed at assumed disk <x>GB/s (UNVERIFIED disk
  BW is the widest uncertainty; absolutes direction-only if
  loadavg > 2).
- H4 (candidate Paris): greedy ids decode to Paris..., wall
  <range>min, <range>s/token decode, hit rate <range>, miss
  <range>MB/token around plan 488. Why: synthetic trunk exact
  vs s115 (9.6e-6), shelf math plan doc; risk is real-shape
  wiring + s115 shared misreading.
- H5 (logits): first-token argmax exact vs ggml, KL(ggml||cand)
  mean <= <0.05> over <n> positions, flips <= <n>. Why: dequant
  exact both sides, QSA selection not binding at Paris length
  (s733 caveat); dense KL precedent 0.0501/0.0302 (s685).
- H6 (RAM safety): no OOM/thrash kill, MemAvailable stays
  > 300MiB, siblings unaffected. Why: gates in runbook 0.3;
  falsified by any kill-criteria trigger, recorded honestly.

Pass lines: s684 = H1+H2+H3 recorded (or exact load error);
tier-B Paris = H4+H5. Kill/park: runbook section 5.
```

## Appendix: verified vs UNVERIFIED index

Verified from files present at prep time: shard names/sizes/
sha256s and geometry (s442, plan); ggml binary locations and
presence; completion/bench/tokenize/server flag spellings cited
in §2/§4 (completion + bench READMEs in the b13368 source clone,
tokenize.cpp usage, s685/s727 harness code); candidate synthetic
CLI + split rejection + output protocol (engine-qwen4 README);
split resolver API (loader-qwen4-split README); board row
titles/statuses/gates (.kanban at base); flock/taskset/host-label
conventions (s442/s684 rows, bench-fair6, CLAUDE rules 12/14);
KL harness shape and dense KL precedents (s685); QSA divergence
finding (s727/s733 row).

UNVERIFIED (verify at run time as marked inline): split
auto-discovery in completion/bench/server and `--shard`
interactions; chat_template presence + eos id in real metadata;
`--reasoning off` / `--fit off` acceptance on this build+model;
server acceptance of shelf flags and multi-token `n_probs`
shape; llama-tokenize on shard 1 alone + output format; VM disk
bandwidth for expert streaming (all wall estimates); RAM gate
sufficiency; `/usr/bin/time` presence; cpu3 affinity; candidate
real-file CLI, shelf flags/stats, checkpoint/resume, full-vocab
logits dump, tokenizer encode/decode at 248320 (all lane B);
QSA top_k unit semantics (s733).
