# engine-v19-kvauto (s314)

**Shipped engine (promoted 2026-12-28, s428, Jon option B+).**
`engine-v19-shapepolicy` (s299) + opt-in `--kv auto` per s301
design option B, T=4096, default unchanged (f32). Anchor-asserted
`transform.py`; banner `v19-kvauto`. Notebook rule-11 flip done
in the promotion PR; `ids_pp128.txt` copied from engine-v17
(same pp128 prompt ids) so the notebook default resolves.

## Hypotheses

Written before any s314 run [VM t1]:

- H1: `--kv auto` resolves f16 iff `cap >= 4096`
  (`cap = prompt_len + gen_count`, score: prompt+1), exact
  at cap 4095/4096/4097 on a tiny probe GGUF (banner
  `kv=` + `kv_auto=cap<N>>=T4096` / `cap<N><T4096`).
  Why: single comparison after cap is computed, before
  allocation (s301 sketch).
- H2: auto below T is bit-identical to explicit f32:
  real-model pp128/gen128 gen_sha `6f9867799d6f`; auto
  at/above T bit-identical to explicit f16 on the tiny
  model (same gen ids). Why: resolution only sets the
  existing `kv_f16` bool; no new numerics.
- H3: explicit `--kv f32|f16` unchanged; last `--kv`
  flag wins; bad value rejects with `(f32|f16|auto)`.
- H4: build unproved -O3, exactly one known simplify
  note (`attn_head_prefill_simd_f16`, as s299). No speed
  claim: resolution is O(1) at startup; f16 short-ctx
  cost (s296 paired dec 0.954 [VM t1]) is why default
  stays f32 and auto only fires at cap>=4096.
- Memory note: real-model cap4095 f32 KV is 896 MiB;
  MemAvailable on this VM was ~0.98 GB at start, so the
  exact-boundary gate runs on the tiny probe GGUF
  (KV 1024 B/token f32) instead of risking OOM; real
  above-T identity follows from H2 tiny + s299 f16 pin.

## Hypotheses checked (s314, `check.py`/`gates.txt`) [VM t1]

- H1 held: tiny probe cap4095 -> `kv=f32
  kv_auto=cap4095<T4096`; cap4096/4097 -> `kv=f16
  kv_auto=cap4096>=T4096` / `cap4097>=T4096`.
- H2 held: tiny auto ids == explicit f32 at cap4095
  (4094 ids, sha `6ba332ee429c`) and == explicit f16 at
  cap4096 (4095 ids, sha `f185eaf24e67`); real
  pp128/gen128 auto gen_sha `6f9867799d6f` (f32 pin),
  explicit f16 `4a9dee8c4031`; `--score --kv auto`
  Gettysburg 316 score+ppl lines byte-identical to f32
  corpus log (ppl 23.2243).
- H3 held: `--kv auto --kv f16` -> f16/off;
  `--kv f16 --kv auto` cap2 -> f32; `--kv auto2`
  rejects rc=1 naming `(f32|f16|auto)`.
- H4 held: build 870,416 B, one known simplify note.
  No speed claim. Real-model above-T run not done
  (memory, see H-note); identity there follows from
  tiny boundary + s299 real f16 pin, same code path.
