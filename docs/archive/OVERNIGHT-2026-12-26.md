# llm.rattle overnight fix loop — 2026-12-26/27

Deadline 07:00 IST 2026-12-27 or model answering basic questions.
Honest scope: Tier-0 q4k-asm proved kernel is immediate gate. Full Qwen
inference in Rattle (tokenizer, weights, transformer) is far larger;
push as far as possible, no fake results, no weakened contracts/axioms/holes.
Benchmarks: kernel asm vs scalar GB/s now; if model inference runs,
prefill+decode tok/s with prompt/hardware/model/quant vs llama.cpp baselines.

## 22:45 IST round 0
- Restore done earlier, warm cache. q4k build FAILED 8 proof errors,
  BAZEL_EXIT:1 CHECK/BENCH 127. Log q4k-asm-log-2026-12-26.txt.
- Errors: grind case-split limit (Maddubs.antt:136), asm flags record
  shape (Maddubs.antt:245), goals in maddubs_dot, scalar_dot, make_data,
  run_dot, check_correctness, bench (float casts).
- Spawned 3 parallel fixers: main.rt harness contracts/float removal;
  Maddubs.antt grind+record; Invariants/Lib reference-body goals.
- Colab access ONLY via tunnel.py exec-state (*.prod.r.colab.dev).
  Proxy/Vault token ~1h from ~22:31 IST — auth death is a hard blocker.

## 22:47 IST fan-out
- Maddubs.antt fixer done: chunk-lanes-total split into low/high grind only;
  by-chunks zero case tuple -> `run (tuple)` (Finishes record constructor).
- main.rt fixer done: harness contracts added, bench f64 removed (integer
  best_ns), unproved local check passes, check vectors identical.
- Invariants/Lib fixer still running.
- Spawned 5 more: Q6_K, GGUF loader, tokenizer, transformer wiring,
  QA/bench harness — isolated dirs under llm-rattle-tier0/, no Colab.

## 22:48 IST QA/bench harness (isolated qa-bench/, no Colab, no crate edits)
- `qa-bench/qa_questions.json`: Jon's 5 questions (capital of France,
  POTUS, JS vs TS, date dd-mm-yyyy, sqrt of i) + expected-answer checks.
  POTUS + date flagged `needs_current_fact`, expected values null —
  inject/verify current facts at runtime, record value+source; classify
  stale-knowledge/no-clock failures separately from inference failures.
- `qa-bench/bench.py`: parses `maddubs {variant} elements=N best_ns=N
  checksum=N` -> Gelem/s (=elements/best_ns) + GB/s (2 B/elem), asm vs
  scalar table, speedup, checksum-match verdict, --json/--self-test.
  Caveat baked into output: 2 B/elem streamed != Q4_K 0.5625 B/elem;
  compare Gelem/s vs ggml (~20.4 Gelem/s VM equiv), not GB/s vs GB/s.
- `qa-bench/model_bench_template.md`: per-run prefill/decode tok/s
  record (prompt/hardware/model/quant/threads/sampling/QA result) +
  baselines: phone Qwen3-0.6B Q4_K_M pp512 116.17/tg128 24.54 (realme
  Dimensity 7050 CPU t4); PC Ryzen 5 3450U Q4 decode ~44.79 (model
  unspecified in memory extract — flagged, fill from wave3 docs);
  Colab CPU 2 cores = tonight TBD row, not rankable vs phone/PC.
- Tested on synthetic lines only (fixture labelled synthetic): self-test
  scalar 16.000 Gelem/s/32 GB/s vs asm 32.000/64, 2.00x, checksum match;
  mismatch + malformed-line + JSON paths verified. No real bench/QA
  results yet — waiting on proved kernel / model inference.

## 22:49 IST tokenizer design (isolated tokenizer/)
- DESIGN.md: Qwen3 byte-BPE from GGUF tokenizer.ggml.* (model=gpt2,
  pre=qwen2); decode-only minimal slice first (id->bytes blob+offsets,
  ~2-3MB, 150-250 LOC, streaming UTF-8 holdback, stop on im_end/
  endoftext); encode = specials-off user text + qwen2 pre-tokenizer
  hand scanner (single digits, Unicode L/N tables = main fidelity
  risk) + lowest-rank merges over sorted pair table (2.4MB, no
  HashMap assumed); hardcoded ChatML + empty-think prefill for basic
  QA, no Jinja, no BOS.
- toy_bpe.py + test_toy_bpe.py: synthetic-merge reference, 8/8 tests
  pass. Tests caught 2 real bugs: '_' dropped by pre-tokenizer
  classes; unreachable merge chain under rank order.
- Blockers: no Qwen3 GGUF on VM (exact vocab/special ids/<think>
  status/template unverified — design asserts at load); Rattle
  proved-subset Vec/sort/IO unknown; Unicode table source/version;
  loader hand-off shape for tokens/merges slices.

## 22:49 IST transformer wiring design
- Delivered `archive/transformer/DESIGN.md` (443 lines, isolated dir; q4k-asm
  untouched, no Colab). Exact per-layer math incl. QK-norm-before-RoPE,
  NeoX rotate-half, GQA j/2 mapping, SwiGLU order, tied embedding.
- Shapes from memory, flagged unverified, totals check out (0.596B /
  1.720B): 0.6B H1024/L28/nq16/nkv8/D128/I3072, 1.7B H2048/I6144,
  V151936 both; KV cache identical both models, 112 KiB/token f16.
  Design rule: dims from GGUF Config, per-tensor Q4_K/Q6_K dispatch
  (Q4_K_M recipe varies), no hard-coded shapes.
- Kernel inventory: 15 kernels; only q4k/q6k block-dot warrant asm fn
  (integer-exact S/M/T, f32 finish in Rattle); rmsnorm/rope/softmax/
  silu/attn/quantize plain Rattle, bounds+totality contracts +
  reference vectors, no float exact-equality specs.
- Precision: f32 activations, Q8_K activation quant shared QKV /
  gate+up, f32 KV ctx<=1024 slice 1. Decode bandwidth-bound; portable
  Simd 2.578 GB/s => ~6 tok/s 0.6B, asm gate decides speed story.
- Smallest slice S0 synthetic 1-layer vs Python -> S1 real GGUF
  1-token logits top-5 -> S2 greedy 64 tok hard-coded prompt ids
  (answers basic questions) -> S3 asm/tiling speed -> S4 tokenizer.
  Est. S0-S2 ~1.4-2.2k LOC, 10-18h focused; stage-B asm proof +4-12h.
- Blockers: config vs actual GGUF header; Rattle std surface
  (exp/sqrt/f16/file IO/threads) needs spike programs; f32 Simd
  codegen unmeasured; proof-rebuild crate granularity; reference
  oracle (Python dequant preferred S0/S1, llama.cpp greedy S2).

## 22:52 IST Q6_K kernel slice (isolated `q6k/`)
- `q6k/DESIGN.md`: exact Q6_K math (210 B block, unpack table, T =
  sum_j scales[j]*C_j, float outside), Stage A `maddubs_dot_u6`
  contract mirroring `maddubs_dot` (AllU6 ≤63, len %32==0, len ≤262144
  — Q4's 1048576 overflows i32 at u≤63), saturation bounds (pair
  ≤16002 << 32767; |T| ≤133169152), Stage B plan (unpack + maddubs +
  scale-word maddwd + bsums correction, acc reset per block), bench
  plan vs ggml 13.71–13.85 GB/s. Proof delta confined to bound lemmas;
  same asm body. No q4k-asm edits, no Colab.
- `q6k/q6k_ref.rt`: standalone exact reference (u6 dot, centered/bsums
  identity, unpack, block T direct vs via-u6). No fake contracts (no
  specs crate in isolated dir; future contract in DESIGN §3).
  Unproved build+run on VM: correctness ok (known vectors incl.
  all-0xFF T=1007872, sizes to 262144, 257 random blocks T identity).
  This checks no proof — reference only.
- Blockers: q6k-asm crate creation gated on Q4_K proved build green;
  Stage B unpack needs vpand/vpor/vpsll in RattleAssembly.Notation
  (none found in library/q4k-asm grep — verify); bsums assumed from
  Q8_K layout.

## 22:49 IST GGUF loader design (isolated gguf/)
- Deliverables in gguf/: DESIGN.md, gguf_ref.py, test_gguf_ref.py.
  q4k-asm untouched, no Colab, no model download.
- Stdlib facts (grep, openrattle-01736db1): File::open/metadata().len,
  io::Read/read_exact, os::unix::fs::FileExt::read_at/read_exact_at
  (pread64), env::args, from_le_bytes, checked_*, slice.get,
  Vec::try_reserve, mapped::Mapped anonymous page arena.
  NO file mmap anywhere in library/std — decision: prefix-read header
  (grow ×2) + read tensor data into page-aligned Mapped arena
  (32-aligned blocks for kernel; Vec<u8> alignment not guaranteed).
- Parser design: pure total fn over &[u8]+file_len, bounds-checked
  cursor, counts capped vs remaining bytes pre-allocation, u64
  checked size math, KV span index + lazy decode (tokenizer arrays
  ~300k strings), tensor spans validated in-file/aligned/disjoint.
  IO shell partial, parser total; Qwen3 validation separate layer.
- gguf_ref.py tested on synthetic Qwen3-shaped Q4_K_M file built in
  /tmp (4,789,472 B, 19 KV, 6 tensors Q6_K/Q4_K/F32): ALL TESTS PASS
  incl. rejection of bad magic/v1/absurd counts/truncation.
- Blockers: no std file-mmap (upstream-sized), Vec<T,Mapped> dialect
  support unverified, proved build Colab-only, real-file diff needs
  a real Qwen3 GGUF (not authorised tonight).

## 22:50 IST round 1 launched
- All 3 proof fixers done. Invariants for scalar/make_data/run_dot/bench,
  Lib.antt 297 lines with dot-prefix-bound, needs entries grind only.
- QA/bench, tokenizer, transformer, Q6_K tracks done (designs + refs).
- Generated fresh cell (tar sha 0a89d33b4c83), launched on warm runtime.

## 22:52 IST repo published
- github.com/jon44ai-svg/llm.rattle main: initial README fd5162c8,
  MVP structure 3ab749e6 (crates/q4k-asm, kernels/q6k, tokenizer,
  transformer, qa-bench, docs/OVERNIGHT). Publish via Git Data API,
  no force-push. Head sha in llm-rattle-tier0/repo-head.txt.

## 22:53 IST round 1 result
- 13 errors (up from 8): new Lib.antt elaboration errors (- scope,
  dot-take-next implicit, omega length-set, .1 projection depth,
  length-replicate numeral types x6) + 2 grind limits in Maddubs.
  Theorem goals not yet reached. BAZEL_EXIT:1.
- Spawned 2 fixers (Lib/Invariants, Maddubs grind).

## 22:53 IST kanban sync
- Main now e48b5a3 (kanban JSONL s1-s104 + CLAUDE.md, parent-pushed).
  Duties: parent=current main on push, update owned rows s1-s30+events,
  10-min pull .kanban -> applysync to kanban Space. Claude Code: s31+.

## 22:56 IST round 2 result
- 6 errors, 31s build. Remaining: simp lane equations argument-open
  (Maddubs:394), requires flat-tuple projections (Lib), check_correctness
  run_dot requires %32 in loop. All other functions' goals closed!
- Repo main 1a5bdf51. Spawned 2 fixers.

## 22:59 IST round 3 result
- 3 errors, all Maddubs.antt: bounds flat-tuple projections x2,
  acc_sum grind depth. Repo main 727281e5. Fixer spawned.

## 23:00 IST round 4 result
- 1 error left: acc_bits grind comparison limit (Maddubs:471).
  BAZEL_EXIT:1. Fixer spawned.

## 23:06 IST rounds 5-7
- R5: 2 errors (- scope, simp bits loop). R6: 1 (bits-16-32 loop).
  R7: 1 (acc_bits final grind; simp normal form still has loaded/ones/
  old-acc lanes unrewritten). Fixer spawned.

## 23:13 IST ROUND 9 — PROVED BUILD PASSES
- BAZEL_EXIT:0 CHECK_EXIT:0 BENCH_ASM_EXIT:0 BENCH_SCALAR_EXIT:0
- correctness ok, checksum -284922 both variants.
- Bench 16777216 elements, Colab CPU 2 cores:
  asm best_ns=3034200 => 5.529 Gelem/s, 11.059 GB/s (2 B/elem)
  scalar best_ns=3401977 => 4.932 Gelem/s, 9.863 GB/s
  asm speedup 1.12x (scalar autovectorized; data 32MB streamed)
- vs ggml: Gelem/s 5.53 vs ~20.4 VM-equivalent = 27%, below 70% gate.
  GB/s not comparable (2 B/elem unpacked vs 0.5625 B/elem Q4_K packed).
- Kanban s1-s30 done.

## 23:16 IST transformer S0 synthetic (isolated archive/transformer-s0/)
- DESIGN §7 S0 done: 1 Qwen3-shaped layer H=256 D=64 nq=4 nkv=2 I=512,
  T=4 causal positions, f32 KV cache, plain f32 matvec. RMSNorm,
  QK-norm before RoPE, NeoX rotate-half RoPE theta=1e6, GQA j/2,
  softmax attn, SwiGLU silu(gate)*up, residuals.
- `ref.py` f64 oracle + `s0.rt` f32 Rattle unproved, identical LCG
  synthetic weights/inputs; all 16,464 intermediate values dumped
  (17 stages x 4 pos) and compared per stage by `compare.py`.
- PASS: worst max_abs 2.7e-6 (act), worst rel-L2 5.8e-7; xout
  6.7e-7 / 2.1e-7 vs tolerances 2e-5 / 1e-5. Negative control:
  interleaved RoPE variant FAILs (xout rel-L2 4.3e-2).
- Rattle f32 math probe (`probe.rt`): exp/sqrt/sin/cos/powf exist
  (core narrow.rt/floats.rt) and work unproved; f32 exp(1.5),
  sqrt(2) bit-exact vs correctly rounded. DESIGN §10 exp/sqrt
  blocker resolved (scalar); f16/threads/IO not probed here.
- `run.sh` reproduces (builds ~2-4s VM). No Colab, q4k-asm untouched.
  Next S1 needs GGUF loader + Q4_K/Q6_K matvec + real Qwen3 file.

## 23:15 IST Q4_K block dot Stage B design (isolated `q4k-block/`)
- `q4k-block/DESIGN.md`: exact integer formulation derived + verified
  vs ggml source on VM (quants.c vec_dot_q4_K_q8_K_generic): 144B
  block, d/dmin f16, 12B packed 6-bit scale/min x8 subblocks of 32,
  qs low-nibbles even subblock / high odd per 64-group.
  vec_dot = d_q8*(f16(d)*S - f16(dmin)*M), S=sum scale_j*D_j,
  M=sum min_j*(bsums[2j]+bsums[2j+1]); tight bounds |S|<=30723840,
  |M|<=2048256 (attained all-0xFF/q=+-127), maddubs pair <=3810,
  fused lane/block <=3840480, i32 row-accum of S overflows at 70
  blocks (per-block epilogue or i64).
- Contract shapes: (a) reuse proved maddubs_dot 8x/block, len-32
  calls meet contract exactly, zero new asm — correctness slice,
  scalar unpack + 8 hsums expected to lose to portable Simd;
  (b) fused q4k_block_dot asm fn (vpand/shift unpack, scale-word
  maddwd, 1 hsum/block) — speed path. Both same requires/ensures
  (lengths, AllQ8, BsumsOf predicate — bsums trust is load-bearing,
  alternatives documented); spec additions q4k_S/q4k_M/BsumsOf.
- `q4k-block/q4k_block_ref.rt` + `oracle.py` (independent Python
  oracle): unproved -O3 build+run correctness ok, 257 LCG blocks
  direct==via-maddubs, checksum -5480483; oracle --check on rt
  stdout passes. No q4k-asm edits, no Colab. Blockers: crate
  sequencing decision, vpand/vpsrlw notation surface, bsums trust
  route, slice-AllQ8/unpack proof difficulty unmeasured.

## 23:16 IST GGUF parser ported to Rattle (isolated gguf-rattle/)
- `gguf-rattle/gguf_parse.rt` (~570 lines): pure bounds-checked total
  parser over &[u8]+file_len per gguf/DESIGN.md §4 — cursor take/take_u64,
  magic/version 2-3, count caps (kv/13, tensor/24, array min-elem) before
  allocation, all 13 metadata types walked by span (arrays bounds/UTF-8
  checked, never materialised; nested arrays rejected, BOOL 0/1), KV
  index + lazy decode for printing, duplicate key/name checks, alignment
  (UINT32, pow2, ≤4096), 20-id ggml type table, checked-u64 byte sizes,
  offset alignment, data_start align-up, tensor spans in-file +
  non-overlapping (sorted). Thin IO shell in main: env::args path +
  File::open/read_to_end whole file (prefix-read/arena = DESIGN step 3,
  not done). No contracts written (no specs crate here; unproved only,
  no proof claimed). q4k-asm untouched, no Colab.
- `gguf-rattle/build.sh`: Tier-0/q6k unproved pattern (direct source-root
  library crates, -O3, threads 2); build ~4.1s on VM, first-try green.
  Std surface used with no blockers: struct/enum/Result/?, Vec push/
  sort_by, slice get, u32/u64::from_le_bytes, checked_add/mul,
  str::from_utf8, env::args, fs::File+io::Read, process::exit, format!.
  Floats printed as bits (Rattle f32 Display 0.000001/1000000 != Python
  repr) so output is exactly diffable.
- `gguf-rattle/check_diff.py`: canonical summary from gguf_ref.parse()
  (type column via minimal raw walker — gguf_ref discards type ids; key
  order cross-checked). ALL DIFF CHECKS PASS: synthetic
  /tmp/synthetic-qwen3-q4km.gguf 26 lines identical (v3, alignment=32,
  data_start=1248, kv=19, tensors=6, Q6_K/Q4_K/F32 sizes+offsets exact),
  alignment=16 variant, zero-tensor file; rejection parity on
  magic/version/kv_count/tensor_count/truncate/truncate-1/empty/
  header-only (rattle exit 1, `error: ...`). Extra parity fuzz (not in
  check_diff.py): 300 random header mutations + 39 truncated prefixes,
  0 accept/reject mismatches vs Python.
- Deliberate divergence, asserted in check_diff.py: alignment=8192
  Python accepts, Rattle rejects (DESIGN §4 cap 4096; also alignment
  must be UINT32). Real-file diff still needs a real Qwen3 GGUF header
  (not authorised); proved build/contracts queue behind q4k-asm/Colab.
  Next slice: DESIGN step 3 prefix-read + Mapped arena, then typed KV
  getters + validate_qwen3.

## 23:20 IST tokenizer decode-only slice in Rattle (isolated tokenizer-rattle/)
- `tokenizer-rattle/tokenizer_decode.rt` (~620 lines incl. IO shell):
  DESIGN §3 minimal slice + §5 decode rules. `build_decoder(buf,
  symbols: &[Span], token_type: &[i32])` (GGUF-loader-shaped hand-off,
  §10; no String/HashMap) -> `Decoder { blob, off: Vec<u32> vocab+1,
  kind }`; control/user-defined/unused -> empty slice, byte `<0xXX>`
  -> 1 byte, normal/unknown byte-unicode decoded via generated
  324-entry uni2byte table (range rule, not literals); unmapped
  codepoint / bad token_type / malformed byte token / count mismatch
  / blob>u32 are Err, no panics. `decode_id` O(1) Option slice,
  `is_skipped` for control-class. No encode/merges/pre-tokenizer
  (§4 later), no contracts (unproved only, no proof claimed).
- `StreamingDecoder`: ≤3-byte UTF-8 holdback after every push,
  invalid bytes -> one U+FFFD per maximal subpart + resync (Python
  codecs incremental errors="replace" semantics, incl. E0/ED/F0/F4
  second-byte ranges rejecting overlong/surrogate/>U+10FFFF),
  flush truncated tail -> one U+FFFD; skipped/out-of-vocab ids emit
  nothing, return false (caller checks stop ids first).
- `tokenizer-rattle/build.sh`: gguf-rattle unproved pattern (-O3,
  threads 2, direct source-root crates); build ~2.3s VM, first-try
  green. Thin shell main: vocab file `<token_type>\t<symbol>`/line +
  ids file -> canonical summary (per-token kind/off/len/hex, per-step
  stream emit/pending, flush, total).
- `tokenizer-rattle/check_diff.py`: ALL DIFF CHECKS PASS. Synthetic
  vocab from tokenizer/toy_bpe.py (256 byte + merges + 3 control)
  + user-defined/unused/unknown/byte tokens + invalid/incomplete-
  UTF-8 normal tokens = 282 tokens; 73 streamed ids (merged, every
  skipped kind, héllo/🌍/שלום split 1 byte/token, invalid sequences,
  OOR ids, trailing incomplete) -> 358 lines exact vs Python
  reference, whose streaming total is pinned to codecs incremental
  decoder. Plus empty vocab, 12 rejection cases (exit 1), 200 seeded
  random id sequences fuzzed vs stdlib with holdback ≤3 checked.
  toy_bpe 8 tests still pass. No Colab, q4k-asm untouched.
- Blockers/next: real Qwen3 GGUF still absent — vocab/blob sizes,
  special ids, `<think>` status unverified; wiring needs loader typed
  KV getters for tokenizer.ggml.tokens/token_type. Next tokenizer
  slice is encode (§4: qwen2 pre-tokenizer scanner + rank merges,
  Unicode category tables decision).

## 23:20 IST GGUF typed getters + validate_qwen3 (isolated gguf-rattle/)
- `gguf_parse.rt` extended 593 -> 1379 lines (DESIGN §5/§6 step 4, no
  Colab, unproved build ~2s): typed KV getters over the span index —
  `get_u32`/`opt_u32`, `get_f32`, `get_str`/`opt_str`, `opt_bool`,
  `array_len`/`opt_array_info` (elem+len from 12-byte header, arrays
  never materialised), `array_str(i)` (walks length prefixes).
  Strict types, no coercion (UINT64/INT32 context, FLOAT64 eps are
  errors); spans re-checked on decode; `ConfigError`
  MissingKey/WrongType/Invalid, separate from format `GgufError`.
- `extract_qwen3_config` (KV only): architecture=="qwen3", required
  qwen3.* u32s >0, GQA head_count % head_count_kv == 0, key_length
  even, eps in (0,1) / rope in (0,1e30) (range check also rejects
  NaN/inf), tokenizer-if-present shape (model gpt2, pre qwen2, tokens
  ARRAY STRING non-empty, token_type INT32|UINT32 length == tokens,
  merges ARRAY STRING non-empty, bos/eos u32, add_bos bool).
  head_count*key_length == embedding explicitly NOT required.
- `validate_qwen3` (config + tensors): token_embd (H,vocab),
  output_norm F32, output.weight optional (absent = tied, present =
  exact (H,vocab)), complete 11-tensor set per layer 0..block_count
  with exact ggml dims (attn_q (H,nq*D), k/v (H,nkv*D), q/k_norm (D),
  attn_output (nq*D,H), gate/up (H,I), down (I,H)), norms F32-only,
  matvec types {F32,F16,Q8_0,Q4_K,Q6_K} (Q5_K/Q4_0 rejected), any
  unexpected tensor rejected (extra layer/bias/rope_freqs), layers
  checked in order so hostile block_count fails at first absent layer.
  Tokenizer vs vocab: tokens_len <= vocab (padding allowed), bos/eos
  < vocab and their token strings non-empty via array_str.
  Tokenizer block absent still validates (weights-only); present-but-
  inconsistent does not.
- CLI: default summary unchanged; `--qwen3-config` prints canonical
  config line (floats as bits), `--qwen3` also validates + prints
  `qwen3 valid vocab= tied_embeddings= tensors=`. Errors exit 1
  `error: qwen3: ...`, usage exit 2.
- `check_qwen3.py` (new): parser synthetic extracts exact
  (40960/1024/2/3072/16/8/128, eps/rope bits, bos/eos, tokens=4) and
  validation correctly rejects it `missing tensor
  blk.0.attn_v.weight` (it is a partial Qwen3). Complete toy pass
  case H256 L2 I512 nq8 nkv2 D64 vocab64 (nq*D=512 != H) tied +
  untied + token_type UINT32 + weights-only + padded-vocab variants;
  57 config/tensor traps mutated one-at-a-time, all
  rejected with the expected message. ALL QWEN3 CHECKS PASS.
- `check_diff.py` still ALL DIFF CHECKS PASS (default output
  byte-identical). No proof claimed; real-file validation still needs
  a real Qwen3 GGUF (token_type INT32-vs-UINT32, pre key, extra-tensor
  strictness are the assumptions a real header would confirm/refute).
  Next: DESIGN step 3 prefix-read + Mapped arena.

## 23:22-23:30 IST — q4k-block Colab proved rounds + fan-out
- q4k-block crate (8x maddubs_dot len-32, exact S/M, bsums proved not
  trusted) unproved check ok, oracle checksum -5480483.
- Colab round 1: 1 error (mid-file `from` in specs/Lib) — fixed imports.
- Round 2: 4 errors (numeral patterns in specs) — zero patterns.
- Round 3: 2 errors (loop-b i32 vs Nat invariant -> b:usize; grind only ()).
- Round 4: 8 errors (numeral patterns in proofs/Lib; omega only ->
  grind only) — theorem check now runs ~100s before failing, deeper.
- Round 5 launched 23:27 IST, awaiting result.
- Fan-out 5 subagents: tokenizer encode, q6k-block crate, transformer
  S1 multi-layer+KV+greedy synthetic, GGUF arena/file-IO probe, QA scorer.
- Synced to repo: gguf-rattle typed getters+validate_qwen3,
  tokenizer/decode, crates/q4k-block.
- Bench so far: q4k-asm proved, asm 11.06 GB/s vs scalar 9.86 GB/s
  (16.7M elem, Colab 2 cores). No model inference yet — no GGUF on VM,
  download not yet authorized.

## 23:38 IST — Qwen3-0.6B Q4_K_M GGUF downloaded to VM (Jon authorized 23:37)
- Official Qwen/Qwen3-0.6B-GGUF has only Q8_0 (639,446,688 B); Q4_K_M taken from unsloth/Qwen3-0.6B-GGUF (exact filename, ~400 MB as authorized). bartowski variant is 484,220,320 B, not used.
- Path: ~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf
- Size: 396,705,472 B; sha256 ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a — matches HF LFS oid exactly.
- Colab copy not done here (coordinator owns runtime); coordinator can pull same URL in Colab and verify same sha.

## 23:37-23:39 IST — persistent Colab OAuth + GGUF authorized/verified
- Colab route switched: custom.google-colab-oauth tunnel.py
  list|assign|exec|unassign; MCP COLAB_NO_QUOTA=1 client.py.
  Verified live runtime m-s-use1c1-2153amfetz79r, FREE subscription.
  Persistence proof pending: first successful call after 00:36 IST
  without re-consent.
- Jon authorized GGUF download. VM verified:
  ~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf 396,705,472 B
  sha256 ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a
  (unsloth/Qwen3-0.6B-GGUF; official Qwen repo Q8_0 only). s68 done.
- Jon: later support Qwen 3.5/3.8/4 (s105-s115 post-MVP).
  Design: metadata-driven arch params, no hardcoded 0.6B constants.
- Slices done (unproved synthetic): tokenizer encode, q6k-block crate,
  transformer S1 multi-layer KV greedy exact, GGUF arena (pread +
  Vec<u8,Mapped> works, no file mmap/f16), QA scorer. Engine-synth
  integration subagent running.
- q4k-block Colab round 5 theorem check running >12 min at 23:39.
- REAL FILE VALIDATION PASS (VM, 23:40 IST): gguf_parse --qwen3 on
  Qwen3-0.6B-Q4_K_M.gguf: ctx40960 H1024 L28 I3072 nq16 nkv8 D128,
  vocab151936 tied_embeddings=true tensors=310, eos=151645 bos=none.
- Jon 23:41 IST reminder: NO google.com subdomains. Colab only via
  *.prod.r.colab.dev proxy (exec-state) + googleapis.com. One exec
  attempt via new tunnel hit colab.research.google.com and was
  declined/blocked; switched to exec-state, GGUF download launched
  in Colab background (HF direct + sha256 verify).
- Colab GGUF downloaded + sha256 verified same ac2d9771...524a (23:41).
- Real tensor types: Q4_K x168, Q6_K x29 (token_embd tied + attn_v +
  ffn_down per layer), F32 x113 (norms). No Q8_0/F16. data_start
  5952192, merges 151387, padding 151654.
- q4k-block round5: 4 errors, goals only in scale_min/u_at returns,
  qsum16 preserved+returns, block_sm overflow/preserved/returns.
  Proof fixer subagent spawned. Log q4k-block-round5.log.
- Repo pushed 94e8257 (slices + kanban + s105-s115).
- Engine-synth PASS: synthetic GGUF->greedy exact vs oracle (4 cases).
  Gap: Q6_K dispatch.
- Dequant-real PASS: Q4_K/Q6_K matvec bit-identical vs Python on real
  tensors; scalar 0.51/0.63 GB/s, ~1.4 tok/s ceiling VM scalar.
- Tokenizer-real PASS: Rattle encode real 151936 vocab 0.28s exact 5/5;
  think specials correction [151667,271,151668,271]; ChatML ids in
  tokenizer/real/results.json.
- Engine-real integrator spawned (Q6_K dispatch + Q1 run).

## 23:46 IST — MODEL WORKS (Q1)
- Engine-real (Q6_K dispatch added): "The capital of France is
  **Paris**." + im_end. Greedy, ChatML empty-think, prompt 40 tok.
- Timing VM 1 thread scalar dequant: prefill 1.89 tok/s (40 tok,
  21.17s, no matmat, logits skipped), decode 1.39 tok/s (9 steps,
  6.47s, ~720ms/step incl 151936x1024 Q6_K logits).
- Jon 23:45: refill rule (todo<=10 -> refill >=100, meaningful only)
  + north star faster than ggml. CLAUDE.md rules 7-10; added
  s116-s180 perf tasks (todo 124).

## 23:52 IST — QA all 5 (empty-think greedy, VM scalar)
- Q1 capital: PASS Paris. prefill 1.89 decode 1.39 tok/s.
- Q2 POTUS: FAIL "George W. Bush" (0.6B knowledge). 1.91/1.35.
- Q3 JS vs TS: FAIL reversed (JS statically / TS dynamically). 1.84/1.35.
- Q4 date: FAIL "2023-04-05". 1.90/1.36.
- Q5 sqrt(i): incomplete in 64 tok, correct polar setup. 1.86/1.36.
Engine correct/coherent; failures are 0.6B greedy knowledge, not
wiring. Variants spawned: thinking mode Q3/Q5, date-in-system Q4/Q2.
Perf spawned: integer Q8_K dot matvec, threading probe + ggml baseline.
q4k-block Colab round6 launched 23:52 with by-hand goal entries.
Repo main f4347f6.
- q4k-block round6: 3 errors (/ scope, 2 grind limits). Round7: 2
  grind limits (qsum16/block_sm returns) even steps=12M. Restructure
  fixer spawned (split conjunction components).
- Perf intdot CHECK PASS: Q8_K quantizer exact vs ggml; int-simd
  Q4_K attn_q 5.37 GB/s cache / stream 4.58, Q6_K embd 4.49 GB/s
  (vs scalar dequant 0.51/0.63). Engine-intdot integration spawned.
- Threads probe: parallelism=4 VM; embd spawn scaling 2.71x @2t.
  llama.cpp building for fair baseline.

## 00:03 IST 2026-12-27 — q4k-block PROVED + QA variants
- q4k-block Colab round8: BAZEL_EXIT:0, check EXIT:0, checksum
  -5480483, known_hi/lo exact. Exact Q4_K block S/M proved.
- QA variants (intdot engine): Q4 date-in-system PASS "26-12-2026";
  Q2 date-in-system PASS "Donald Trump"; Q3/Q5 thinking correct
  direction (TS superset+type safety; sqrt(i) equations) but still
  in <think> at 256 tok — need gen 512.
- Engine-intdot Q1: prefill 4.03 decode 4.29 tok/s (vs scalar
  1.89/1.39); variant runs decode 5.75-7.07 tok/s (contention varies).
- QA thinking gen512: Q3 PASS (TS superset, type checking; decode
  6.83 tok/s), Q5 PASS (1/sqrt2 + i/sqrt2; 6.56 tok/s).
  ALL 5 QA PASS with fit prompting: Q1 empty-think, Q2/Q4 date in
  system, Q3/Q5 thinking. Empty-think alone: 1/5 (0.6B limits).
- q6k-block Colab round1: mid-file from error; imports hoisted +
  numeral patterns fixed preemptively, round2 launched 00:12.

## 00:19-00:21 IST — ggml baseline + machine labels
- Jon: use prebuilt llama.cpp, label EVERY bench [VM]/[Colab 2-core]
  + threads, never cross-compare machines.
- Prebuilt b13368 (7b923e60a) tarball sha256
  20bc773e5520fd593df1cd7f51d9845f4b7e565296fbda940db739727358ba83
  verified vs release digest, ~/workspace/tools/llama.cpp-prebuilt/.
- [VM] ggml prebuilt b13368 t1: pp128 27.50±10.86, tg128 7.30±0.56.
- [VM] ggml source-native 2d190d496 t1 (earlier, for reference only):
  pp128 61.19±12.13, tg128 16.17±1.23. Huge variance = VM steal/
  contention; interleaved reruns needed for fair ratio.
- [VM] llm.rattle intdot t1: prefill-as-decode ~12 tok/s, decode
  6.83 tok/s (Q3 thinking512). [Colab 2-core] q4k-asm kernel:
  asm 11.06 GB/s scalar 9.86 GB/s (not comparable to VM numbers).
- [VM] ggml source t4: pp128 19.52±1.09 tg128 8.07±10.42 (steal).
- [VM] engine-threaded Q1: t1 decode 5.54, t2 5.96/3.94, t4
  3.88/2.65 tok/s — threading no gain under VM quota, as predicted.
- q6k-block round4 [Colab 2-core]: goals scale_at/u_at/pad_q/
  qsum16/block_sm. Proof fixer spawned (q4k pattern).
- [VM t1] perf-prefill tlane4 Q4_K 21.5-24 Gelem/s, tlane Q6_K
  20 Gelem/s, T=32 saturates; extrapolated pp128 ~52 tok/s matmat
  (vs [VM t1] ggml prebuilt pp128 27.5, source-native 61.2).
- 00:37 IST Colab runtime died (404 kernels on proxy) during q6k
  round5 verdict check — theorem stage passed, verdict unknown.
  MCP list_runtimes via googleapis: 401 invalid credentials.
  Persistence NOT proven; Colab blocked pending parent/Jon refresh.
  VM work continues.
- Repo main 3fea4d4.
- [VM t1] engine-prefill: pp128 36.45 tok/s (intdot 16.34),
  decode 10.5 tok/s, Q1 prefill 24-26 decode 9.3-11.2.
  vs [VM t1] ggml prebuilt pp128 27.5 tg128 7.3 (ahead this
  window), source-native pp61 tg16 (ahead of us). Steal caveat.
- [VM t1] perf-repack: Q4 r64-nib stream 11.6-11.8 GB/s orig
  (102% ggml AVX2 vec_dot denom), Q6 r32-i8 14.9-16.3 (108-118%),
  bit-identical, +17% size, load ~0.9s. Engine-repack spawned.
- [VM t1] engine-repack: pp128 35.7, decode 24-25.5 tok/s
  (Q3 gen128 25.50), repack 0.94s, RSS 878MB (orig+repacked).
  vs [VM t1] ggml prebuilt pp128 27.5 tg128 7.3; source-native
  pp61 tg16. Interleaved same-window rerun still needed (steal).
- [VM t1] fair interleaved quiet window: ggml pp128 105-122
  tg128 35-40; llm.rattle pp128 33.7-34.9 decode 21.2-21.7.
  Ratio ~32% prefill, ~57% decode. Earlier low ggml numbers were
  steal. North-star gap remains prefill matmat + decode kernel.
- engine-v2: text prompt Q1 Paris in-engine tokenizer+sampler;
  repack-only RSS 515MB but prefill-from-repack slower;
  orig-drop steady RSS ~494MB after prefill.
- 01:02 IST Colab OAuth reconnected; runtime alive, cache intact
  (404 was expired proxy token, refreshed via MCP googleapis).
- [Colab 2-core] q6k-block PROVED round5: BAZEL_EXIT:0,
  checksum -13529861, correctness ok, DONE 22:37:29Z.
  All three kernels proved: q4k-asm, q4k-block, q6k-block.
- Persistence test due after 02:00 IST.
- Repo main 61640f4 (CI workflow). GH Actions workflow_dispatch
  triggered 01:26 IST [GH Actions] python+unproved+proved.
- matvec-proved rounds: 1err -> 3err -> 1err.
- [VM t1] engine-v4 n4: pp128 38.3 orig-drop / 32.2 repack
  (RSS 489MB), decode 22. [GH Actions] python green, unproved/
  proved build steps failed (debugging). matvec rounds to 5.
- [Colab 2-core] matvec-proved PROVED round6: BAZEL_EXIT:0
  row_checksum -2168985 correctness ok. Q4 row S/M exact.
- Kanban reconciled: todo84 doing9 done86 blocked1.
- 02:00 IST Colab OAuth persistence PROVEN: MCP list_runtimes
  via googleapis succeeded without re-consent, runtime alive.
- Repo main 9a00f48. [VM t1] engine-v5 pp128 39.5 decode 28.2.
- matvec-q6-proved round1 3 errors, fixer spawned.
- [VM t1] engine-v6 prefill attn SIMD pp128 49.1 decode 27.7.
- [VM t1] perf-decode2 r64-nib-x16-u4 attn_q 14.7 GB/s orig.
- [GH Actions] dispatch 52028500895 ALL GREEN python+unproved+proved.
- Repo main 0969cb4. [GH Actions] proved cold 11m41s all green.
- [VM t1] engine-v7 decode 27.8 pp128 45.9, bit-identical.
- 02:30 IST Colab OAuth 401 again (1h token, refresh not working).
  Switching proved rounds to [GH Actions] (cold 11m41s green).
- [VM t1] fair v7 vs ggml: pp48.4/124=39%, decode28.1/38.7=73%.
- [VM t1] engine-v8 chunk64 orig pp128 49.7, chunk128 repack 44.4.
- [VM t1] perf-prefill3 i16 wu +14% kernel.
- [VM t1] engine-v10 pp128 ~55 decode ~30 (early runs).
- [VM t1] engine-v11 pp128 56.2 orig / 49.0 repack, decode ~30.
- [GH Actions] proved job failure = matvec-q6 goals, fixer spawned.
- [VM t1] fair v11 vs ggml pp53.9/117.5=46% decode28.8/37.7=76%.
- [VM t1] engine-v12 pp128 58.9 early.
- QA v12 fit prompting: Q1/Q2/Q4 PASS both attn modes; Q3/Q5
  think trajectories diverge, no final answer (intdot-era 5/5
  was different prompt path). Strict 3/5, scorer 4/5 simd.

## 04:21 IST 2026-12-27 — coordinator resume after compaction/restarts
- Remote main still ff5cc79; local unpublished work intact:
  engine-v12, archive/bench-fair3, profile2, qa-final, qa-final-exact,
  engine-threaded2, perf-logits (now copied to repo, binary
  excluded), README, matvec-q6 t-sum-step proof fix (synced
  from openrattle checkout to repo crate).
- README speed claim softened: v12 ~58/~30 [VM t1] is
  probe/paired-window, ggml ~117/~38 [VM t1] is fair v11
  window; ratio ~50%/~79% is an estimate until v12 fair bench.
- CI python job: added commandcode kernel/sampler/attention
  reference tests (their branch-verified proposals).
- Kanban local counts: todo150 doing40 done99 blocked1
  (290 rows; refill rule not triggered).
- Next: publish, dispatch [GH Actions] proved+unproved for
  matvec-q6 verdict, fair bench v12/threaded2 [VM], QA scorer
  sqrt pattern + think-path check, kanban reconcile/Space sync.
- Published main 6ce63fadbf13c932f769c74a3aba5889956c39f96105936e18b2d20178c280cd
  (delta publish, 211 changed/new files, parent ff5cc79, no force).
- [GH Actions] workflow_dispatch 52044469431 (unproved+proved)
  + push run 52044456171 on 6ce63fa; matvec-q6 verdict pending.
- Spawned 5 subagents: archive/bench-fair4 [VM], qa-fix, kanban-reconcile,
  ci-audit, perf-next. Coordinator owns publish/CI dispatch.
- [GH Actions] dispatch 52044469431: unproved green; python
  FAILED in new commandcode step (coordinator omitted gguf dep;
  kernels q6k/layout/matvec need gguf-py; fixed pin gguf==0.19.0,
  verified locally [VM] all three pass); proved FAILED 4/5
  targets, matvec-q6 t-sum-step grind no-proof (distributivity
  link missing, Lib.antt:549-550) — proof fixer spawned.
- Published main 667e28747ea6f85ec0cbb5182674b3644748a8583c31cb54002803aea819d4cf
  (CI gguf pin). [GH Actions] push run 52045127821: python +
  unproved GREEN (commandcode kernel/sampler/attention refs now
  in python gate). Proved verdict awaits matvec-q6 proof fix.
- Subagent results integrated locally (publish pending):
  * perf-next q6_n8v4 Q6 prefill matmat paired 1.70-1.87x vs
    tlane [VM t1], bit-identical; proj pp128 ~58->~61.3 (+5.8%).
    engine-v13 integrator spawned (simplify-refusal gate).
  * qa-fix: scorer sqrt pattern fixed (14/14 tests; qa-final-exact
    rescores 4/5+1 partial); think bug = generatable() masks
    <think>151667/</think>151668 kind=4, prompt ids identical to
    intdot. qa-thinkfix spawned (unmask think pair only).
  * ci-audit: proved job now runs matvec binaries+oracles;
    unproved flipped to gate (continue-on-error removed);
    proved flip after 5-crate green + warm repeat.
  * kanban reconcile applied: 182 ids todo62 doing6 done113
    blocked1 (append-only latest-row counts; s121/s122/s173 todo).
- matvec-q6 t-sum-step fix v2: mul-centered-parts distributivity
  per part of c (centered-step-abstract pattern), synced repo +
  openrattle checkout. Publishing + [GH Actions] redispatch.
- Published main c30dbd644c6ce5112722c11e8a9ae16dd350fa79a3c8243cf36decc8e97c3ddb.
  [GH Actions] push 52045416595 python+unproved GREEN;
  dispatch 52045421684 python+unproved GREEN, proved FAILED
  4/5 targets but progress: t-sum-step fixed, exactly 1 error
  left — block_t returns goal (tight Within needs explicit
  q6k-t-within instance). Proof fixer round 2 spawned.
- qa-thinkfix: mask fix SHIP. Scorer 5/5 + fit 5/5 gen512,
  strict 5/5 gen1024 [VM t1]; Q1/Q2/Q4 + pp128 gen_sha
  6f9867799d6f unchanged. README QA updated; archive/qa-thinkfix/
  copied to repo (binary excluded), publish pending batch.
- Published main e8506726023d84b6553a74f174cf5fde2274699792d48f0f5321b842083a5e71.
  [GH Actions] dispatch 52046339271 ALL GREEN python+unproved+
  proved (job 160926944217 success, bazel elapsed 68.5s warm,
  binaries+oracles ok). matvec-q6-proved is PROVED; 5/5 crates.
  Kanban s33 done. Proved flip after one warm repeat green.
- archive/bench-fair4 [VM t1] v12 orig pp57.18/dec28.30 vs ggml
  pp122.74/tg38.95 = 46.6%/72.7%; repack 49.56/27.61.
  [VM t2] threaded2 orig 79.08/37.14 vs ggml 168.96/42.84
  = 46.8%/86.7%. Contended attempts not quoted.
- engine-v13 SHIP: Q6 n8 orig pp paired +7.3% pooled n=11,
  probe2 61.43 vs 58.72 [VM t1], bit-identical, simplify PASS.
- Spawned engine-v14 (Q4 vector epilogue) + perf-repack-q6n8.
- Published main 67f1722f70b173c0e51d083031f9202e694d8e0738468d113febd538a8168d73.
  [GH Actions] dispatch 52047270350 warm repeat ALL GREEN
  python+unproved+proved; proved flipped to gate locally
  (continue-on-error removed), publish pending batch.
- Kanban Space applysync applied 12 updates + log note.
- perf-repack-q6n8 SHIP prototype: rep_q6_n8v paired 1.78x
  vs matmat_rep_q6 [VM t1], bit-exact, proj repack pp +~6%.
- engine-v14 SHIP: Q4 vector epilogue orig pp paired +4.3%
  probes pooled n=12 [VM t1], bit-identical, simplify PASS.
  R8 Q4 NO-SHIP pooled 0.961.
- Spawned engine-v15 (repack Q6 n8 + repack Q4 epilogue) +
  perf-decode-next.
- Published main ba9fe66633b0ff51eb252b3aaaf6f9cf2516f0fc49375620f4907dbec3b63374.
  [GH Actions] dispatch 52048741935 ALL GREEN with proved as
  required gate (python+unproved+proved success).
- engine-v15 SHIP both repack slices: repack pp paired
  +14.4% pooled probes n=14 [VM t1], bit-identical.
- perf-decode-next SHIP slice-meta16-u8: Q4 stream paired
  1.026 [VM t1], projected decode +1.4%, bit-exact.
- Spawned engine-v16 (decode meta16) + perf-attention-next.
- Published main 1d1360be8982eefc12b7a8567304822a5a9fa0a3e148b42efc1743b2d8b0b15d
  (engine-v15 + perf-decode-next). [GH Actions] push run
  52049710085 success (python+unproved gates; proved is
  dispatch/schedule gate, last dispatch 52048741935 green).
- perf-attention-next SHIP prototype pair_fused: decode attn
  GQA pair-share bit-identical paired 1.193 ctx128 / 1.204
  ctx512 / 1.169 ctx2048 [VM t1], projected decode +1.7%
  ctx~191. FMA variant +4-6% more but numerics change,
  gated, not shipped. Online softmax/vexp no gain.
- engine-v16 HOLD (do not ship as-is): slice-meta16-u8
  integrated bit-identical, simplify PASS, gen_sha
  6f9867799d6f, but paired decode pooled 0.996 all-mode
  (rep 1.004 n=31, orig 0.988 n=21) [VM t1] and RSS
  +47,710,208 B (+45.5 MiB, keep-u8+add-i16; perf README
  +23.9 MB assumed i16 replacing u8). Options: drop u8
  (+23.9 MB) + quiet re-bench, or slice-u8 fallback.
  archive/engine-v16/ copied to repo as HOLD record (no binary).
- Spawned engine-v17 = v15 + pair_fused decode attention +
  think-token mask fix (canonical integration), gates:
  simplify clean, gen_sha 6f9867799d6f, Q3 --think first
  token 151667, paired decode vs v15 [VM t1].
- Published main 5dc051fcd44d0663415fe8d2aee8a5e700a09b07f06f51e742d9f6eae0a294d6
  (engine-v16 HOLD + perf-attention-next + log/README).
- [GH Actions] push 52051694553 + dispatch 52051710734
  (unproved+proved) on 5dc051f ALL GREEN/success.
- engine-v17 SHIP (v15 + pair_fused decode attention +
  think-token mask fix, v16 HOLD excluded): simplify PASS
  zero notes, CHECK PASS bit-identical vs v15 (Q1 Paris,
  pp128 gen_sha 6f9867799d6f, --attn w checksum unchanged),
  Q3 --think gen[0]=151667. Paired decode repack pp128
  gen128 pooled median 1.013 (n=14, cpu3 1.014/cpu2 0.987)
  [VM t1], prefill control ~1.000, RSS flat. Long-ctx gain
  unpinned (gen256 pooled ~1.006; pp512 EOS-short).
  engine-v17/ copied to repo (no binary), publish pending.
- Spawned archive/bench-fair5: v17 orig/repack vs ggml b13368
  interleaved [VM t1] final fair ratio.
- Published main a30512ee644da381da3576a299b77a824d19929e6eabcdcf14f4bf8a7ee5f924
  (engine-v17 + README/log/kanban). Kanban Space applysync
  s92/s93/s94/s95 + log note applied.
- archive/bench-fair5 final fair [VM t1] v17 vs ggml b13368,
  5 interleaved rounds cpu3, gen_sha 6f9867799d6f all runs:
  ggml pp122.01/tg37.89; v17 orig pp64.39/dec28.45 =
  52.8% pp / 75.1% decode (paired 53.0%/76.7%); v17 repack
  pp57.29/dec28.22 = 47.0%/74.5% (paired 47.4%/73.5%).
  North star not reached (ggml leads 1.89x pp, 1.33x dec
  orig [VM t1]); vs fair4 v12 46.6%/72.7% improved.
  Caveats: tg depth-0 vs engine ctx128-254; ggml zen4
  AVX-512/VNNI vs portable SIMD; round5 mild steal kept.
- Published main 8d24f2fb260d2c928a13b6de89a0552cf220a3f99cf07e6ae66846020747b959
  (archive/bench-fair5 + README/log/kanban). Final [GH Actions]
  dispatch (unproved+proved) + push CI check next.

## 06:35 IST 2026-12-27 — overnight wrap-up (deadline 07:00)
- Model works: engine-v17 Qwen3-0.6B Q4_K_M answers basic
  questions. QA fit prompting + think mask fix: scorer/fit
  5/5 gen512, strict complete finals 5/5 gen1024 [VM t1];
  empty-think alone 1/5 (0.6B limits). Answers: Paris;
  Donald Trump (wrong "since 2017" gloss); TypeScript is a
  superset of JavaScript, type checking, compiles to JS;
  26-12-2026 (date injected); sqrt(i)=sqrt2/2 + i sqrt2/2.
- Proved crates 5/5, no weakened contracts/axioms/holes:
  q4k-asm, q4k-block, q6k-block, matvec-proved,
  matvec-q6-proved. Engine itself is unproved build.
  Kernel [Colab 2-core] asm 5.529 Gelem/s (11.059 GB/s
  unpacked) vs scalar 4.932 (9.863), 1.12x, ~27% ggml-equiv.
- Speed final archive/bench-fair5 [VM t1]: v17 orig pp64.39/
  dec28.45 vs ggml b13368 pp122.01/tg37.89 = 52.8%/75.1%
  (paired 53.0/76.7); repack 57.29/28.22 = 47.0/74.5.
  [VM t2] threaded2 (v12-era) 79.08/37.14 vs ggml
  168.96/42.84 = 46.8%/86.7%. North star NOT reached.
- Repo main 8d24f2fb260d2c928a13b6de89a0552cf220a3f99cf07e6ae66846020747b959
  before this wrap-up log publish. [GH Actions] push
  52053674992 success; dispatch 52053682231 ALL GREEN
  (python+unproved+proved gates).
- Kanban repo: 182 ids, done114 todo62 doing5 blocked1
  (latest-row counts; refill not triggered, todo>10).
  Space applysync s92/s93/s94/s95 applied. s136/s140
  commandcode thread-pool still doing; s121/s122/s173
  deliberately not done.
- Blockers/next: prefill matmat gap (ggml 1.89x [VM t1]),
  decode logits Q6 22.66% + kernel bandwidth, threading
  unmeasured on unquota'd 3450U, Colab OAuth refresh
  broken (401 02:30 IST; GH Actions is proved route),
  Gofile public cache copies still to delete (Jon
  approval), Qwen 3.5/3.8/4 s105-s115 gated on download
  authorisation. v16 meta16 HOLD; FMA attention gated.
