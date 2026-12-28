# s512 Proved loader GGUF scope [VM static + python gates]

Scope (disjoint from s509 q8k / s510 attn-softmax / s511 tokenizer /
s513 sampler): what a *proved* GGUF loader crate would contain, what
it would prove, what blocks it, and the slice order — scoping only.
No engine change, no new crate, no proof contract/axiom/CI gate
weakened, no downloads, no promotion. Sources: `loader/gguf/DESIGN.md`
(§4 parser design, §5 arch layer), `loader/gguf-rattle/gguf_parse.rt`
(1379 lines, unproved port), shipped `engine-v19-kvauto/engine.rt`
loader (parse_header :358, validate_qwen3 :672), `fuzz-gguf/`,
`docs/AUDIT-SAMPLER-LOADER-TOKENIZER-2026-12-27.md` s375,
proved-crate pattern (`crates/q4k-block`, `crates/q8k-quantize`
skeleton s239/s445, `tools/check_proved_ci.py` s343).

## Hypotheses

Written before running any check below (CLAUDE rule 12).

- H1: No loader code is in the proved set today: check_proved_ci.py
  lists exactly the 5 kernel crates, and neither gguf_parse.rt nor
  engine.rt's parse_header carries requires/ensures contracts
  (grep count ~0; engine's 2 hits are elsewhere). The loader's
  assurance today is fuzz + strict probes, not proof.
- H2: The two parser copies have diverged in interface and strictness:
  loader/gguf-rattle returns Result<Header,GgufError> with typed
  errors; engine returns Option<Header> and validate_qwen3 panics
  (fail()) on bad config. A proved crate must pick one source of
  truth or the proof covers a parser the engine does not run
  (q8k-quantize verbatim-extraction problem, s445 pattern).
- H3: The provable core is small and total: cursor take/checked
  arithmetic + count caps + span/alignment/overlap validation over
  &[u8] (DESIGN §4 headline: Ok ⇒ every tensor span ⊆ file_len,
  alignment-aligned, pairwise disjoint; terminates on any input).
  IO shell, arena load, tokenizer-array materialisation, and
  validate_qwen3 arch facts are outside the v1 proved unit
  (DESIGN: "IO shell partial, parser total").
- H4: Existing executable gates pass as the pre-proof baseline
  [VM t1]: tools/check_fuzz.py (GGUF 433 cases incl. s269 strict)
  and loader/gguf/test_gguf_ref.py both exit 0 in seconds — these
  become the proved crate's oracle/diff harness, q4k-block pattern.
- H5: Blockers are spec-surface, not algorithm: (a) Vec<Span>/
  Vec<TensorInfo> growth + sort-for-overlap need list/array spec
  lemmas the kernel crates (fixed 144/210B blocks) never needed;
  (b) String/UTF-8 validation of keys/names; (c) u64→usize
  conversion discipline; (d) no file-mmap in std (DESIGN §2/3) so
  the proved unit cannot include the actual weight load. Expect
  at least (a)+(d) confirmed by grep of existing specs/crates.
- H6: Panic-freedom is not currently machine-checkable in the
  engine copy: parse path contains unwrap/expect/indexing or
  fail() reachable from hostile input in validate layer, even if
  parse_header itself is Option-clean. Count sites in
  engine.rt:255-~1100 vs gguf_parse.rt parse path.

## Findings [VM static + python gates, 2026-12-28]

### Current state: fuzz-assured, not proved
- Proved set is exactly 5 kernel crates (`tools/check_proved_ci.py:13`:
  q4k-asm, q4k-block, q6k-block, matvec-proved, matvec-q6-proved);
  no gguf/loader mention in any `crates/*/BUILD.bazel` or specs.
- Zero contracts in either parser copy: grep requires/ensures/
  #[total]/assume/axiom/admit/sorry over `gguf_parse.rt` = 0;
  engine.rt's only 2 hits are comments at :4813/:6837, not loader.
- Baseline gates green [VM t1]: `tools/check_fuzz.py` ALL PASS 0.2s
  (GGUF 433 cases, 263 parsed / 170 clean-rejected, incl. s269
  strict); `loader/gguf/test_gguf_ref.py` ALL TESTS PASS (~10s,
  synthetic 4,789,472B, sha256 9b75949d297cab1c). These are the
  oracle/diff harness a proved crate would reuse (q4k-block pattern:
  exact stdout vs oracle.py --check).

### Two divergent copies — pick the shipped one
| | engine-v19-kvauto (shipped) | loader/gguf-rattle (unproved) |
|---|---|---|
| interface | `parse_header -> Option<Header>` :358; validate -> Config, 27 `fail()` sites :510-875 | `Result<Header,GgufError>` :371; validate -> Result<_,ConfigError> :1046 |
| ggml types | 5 (F32/F16/Q8_0/Q4_K/Q6_K) `type_block` :285 | 20-id table :278 |
| count caps | flat 100k kv/tensor, 10M array elems | remaining/13, /24, remaining/min_elem |
| BOOL byte | not validated (get_bool `!= 0`) | validated 0/1 :262 |
| byte_size | elems checked_mul, `elems % block_elems` | `dims[0] % block_elems`; first mul `(dims[0]/block)*block_bytes` UNCHECKED :330 (overflow wrap/panic on hostile dims[0] — loader copy only, not shipped) |
| overlap | O(n^2) pairwise :479-494, unchecked `offset+byte_size` (safe only via earlier checked end<=file_len) | sort spans + neighbour check :479 |
| keys/names UTF-8 | byte-compare only | byte-compare in parse; UTF-8 only in getters/print |
| data_start | usize (try_from) | u64 |

Neither copy does DESIGN §4's eager key/name UTF-8 validation.
Recommendation: extract the **engine copy verbatim** (q8k s445
pattern) so the proof covers the parser that ships; adopting the
loader copy's stricter semantics (BOOL, 20 types, remaining-based
caps, Result errors) is an engine change needing gen_sha re-gating
and Jon's strict-vs-compatible calls (s375 debt list), sequenced
before extraction, not smuggled into it. The engine's O(n^2)
overlap is also the more provable form — no sort spec needed.

### Provable v1 unit (DESIGN §4 headline, engine-shaped)
Pure, total, over `&[u8]`: Cur::take/u32/u64/string_span/skip_value
+ parse_header. Contract to state:
- Termination on any input (loops bounded by 100k/10M caps, cursor
  strictly advances; skip_value recursion depth <=2 since nested
  ARRAY rejected — or rewrite iterative to dodge recursion spec).
- Ok => version in {2,3}; alignment pow2 in 1..=4096;
  data_start <= file_len; every tensor offset%alignment==0,
  data_start+offset+byte_size <= file_len (checked), spans pairwise
  disjoint; kv keys and tensor names pairwise distinct;
  byte_size = elems/block_elems*block_bytes with elems = prod dims.
- No panic: 13 indexing sites in engine parse region (:381-494)
  each need a span-in-bounds invariant carried in the loop state;
  getters (:510-670, 13 more indexing sites, unchecked u32_at/
  f32_at on val_start) need the val-span invariant parse_header
  currently does not export in Header's type — either export it as
  ensures or re-check with .get() in getters (loader copy does the
  latter; small engine diff, gen_sha-neutral if behaviour identical
  on valid files — verify, don't assume).

### Blockers (spec surface, confirmed by grep)
- No Result/Option/sort/from_utf8 anywhere in the 5 proved crates'
  src or specs (0 hits each); Vec appears only as fixed-shape
  unpack/bsums helpers, String once. A loader crate is the first
  proved unit needing: Option-returning total functions, Vec<Kv>/
  Vec<Tensor> push-growth invariants, span-slice equality in dup
  checks, u64<->usize conversion discipline (17 `as usize` +
  20 `as u64` in engine loader region), allocation-failure story
  (neither copy uses try_reserve; push abort is outside the
  contract unless stated).
- No file-mmap in std (DESIGN §2/3): weight load/arena/IO shell
  stays partial/unproved; proof covers header parse only. Load
  correctness (bytes landed = file bytes) remains fuzz/gen_sha.
- validate_qwen3 is NOT v1: 27 fail() panic sites, format!-built
  layer names, `resolve()` unwrap :861, arch policy debt (s375:
  huge context_length, padding_token_id, v2 acceptance). Proving
  it needs a Result refactor of shipped code first — separate row,
  Jon's promotion-adjacent call.
- CI wiring is a shared edit: check_proved_ci.py hardcodes 5 crates
  and asserts q8k-quantize absent from proved job; a 6th crate
  needs ci.yml proved-job staging + gate update in one parent-owned
  change (s507 found the gate substring-weak; strengthen then).
  Proved job is dispatch/schedule-only, never push/PR (known gap).

### Slice order (each independently gateable)
0. Skeleton `crates/gguf-loader/` (q8k s239/s445 shape): engine
   parse_header+Cur+type_block verbatim, harness diffed exact
   against check_fuzz 433 cases + synthetic ref; unproved CI only,
   explicitly absent from proved job. Gate: 433/433 + synthetic.
1. Cur totality contracts (pos<=len, take advances-or-None).
2. skip_value + count caps: termination + val-span invariant.
3. Tensor table: dims/byte_size/alignment/data_start ensures.
4. Headline: disjoint + dup-free + spans<=file_len (O(n^2) form).
5. Getters span-safety (needs exported invariant or .get() recheck).
6. Only then: BUILD.bazel + specs/proofs + proved-job wiring (6th
   crate) via parent; validate_qwen3/IO/tokenizer-arrays stay out
   (tokenizer = s511, sampler = s513, arch layer = future row).

Out of scope permanently for this crate: GGUF writing, split/BE/v1,
dequant, tokenizer construction, arch semantics, file-mmap.

## Hypotheses checked
| # | predicted | measured | verdict |
|---|---|---|---|
| H1 | loader not proved, ~0 contracts | 5 kernel crates only; 0 contracts gguf_parse.rt, engine hits are comments | held |
| H2 | copies diverged interface/strictness | Option+fail() vs Result; 5 vs 20 types; flat vs remaining caps; BOOL; sort vs O(n^2) | held |
| H3 | provable core = cursor+caps+spans, IO/arch out | parse region ~255 lines pure; validate/IO separable as scoped | held |
| H4 | fuzz + ref gates pass [VM t1] | check_fuzz ALL PASS 0.2s 433 cases; test_gguf_ref ALL PASS | held |
| H5 | blockers spec-surface (Vec/sort/UTF8/mmap) | 0 Result/Option/sort/from_utf8 in proved src+specs; no file-mmap (DESIGN §2) | held, stronger: even Option is new |
| H6 | panic-freedom not machine-checkable in engine copy | parse Option-clean but 13 indexing sites; validate 27 fail() + resolve unwrap :861 | held |

Changes: none to engine/crates/CI. New finding for parent: loader
copy's unchecked first mul in tensor_byte_size (:330) — unshipped,
fix or fence before anyone ports that copy. Follow-ups: slice 0
skeleton row; strictness-adoption decision (Jon) before extraction
if loader-copy semantics are wanted in the proved unit.
