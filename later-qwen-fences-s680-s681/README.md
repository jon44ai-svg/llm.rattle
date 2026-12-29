# s680/s681 — Later-Qwen real-file loader fences (metadata only)

Overnight unblock lane (plan Reprioritization #2 item 7): s680/s681
are the next later-Qwen fences; metadata-only scope approved to
07:30 IST, full downloads paused (s442/s684 stay gated on Jon
unpausing the broker resume + shard sha256). Inputs already proven:
s683 (PR #378, GH Actions run 52403267068) Qwen3.8 arch=`qwen35`
65 layers / 866 tensors and Qwen4 `qwen4exp` 40L / 882 tensors;
s442 real headers (`models-later-qwen/README.md`): Qwen3.5-0.8B
real file on disk (sha256 `bd258782…dc517`), Qwen4 shard 1
sha-verified on disk, shards 2/3 header inventories via range
requests. Synthetic validators s106/s114 live in
`archive/loader-qwen35/` + `archive/loader-qwen4/`; this lane
resurrects them (rule 13, `git mv` back to `loader-qwen35/` +
`loader-qwen4/`) and teaches them the real-file forms, naming
kernel-missing types instead of rejecting the whole file or —
worse — silently accepting types no kernel dispatches.

Scope fence: header/metadata validation only. No weight download,
no load, no generation, no engine trunk work (s682 hybrid trunk
and s684 Qwen4 load stay gated). Accepting a header here is NOT
an engine-support claim; `kernel_missing` in the returned config
is the contract s682/s684 inherit.

## Hypotheses

Written before any s680/s681 code/test runs (CLAUDE rule 12;
the archived synthetic checks currently fail to import from
`archive/` because their `../loader/gguf` path assumed the
pre-archive location — resurrecting is part of the fix).
All [VM t1], metadata only.

- H1 (s680 real Qwen3.5-0.8B accepts, named): the s106 validator,
  extended for the real-file deltas (Q5_K matvec attn_qkv/ssm_out,
  Q8_0 ssm_alpha/beta + other small matvec, separate
  attn_qkv+attn_gate and ssm_alpha+ssm_beta forms, no
  recurrent_layers/nextn keys, tokenizer pre `qwen35`), accepts
  `~/workspace/models/Qwen3.5-0.8B-Q4_K_M.gguf` (header parse;
  sha256 asserted `bd258782…dc517` before trusting it) and
  reports quant types present + `kernel_missing` naming exactly
  the types llm.rattle cannot dispatch yet. Why: s442 inventory
  says those are the only deltas; any further fence hit is a
  finding, recorded, not loosened blind.
- H2 (s680 Qwen3.8-27B metadata fence): the same validator,
  fed a synthetic header carrying the s683-proven Qwen3.8
  geometry/type histogram (qwen35, 65L, hidden 5120, FFN 17408,
  heads 24/kv4, 866 tensors, Q5_K/IQ4_XS/Q8_0/Q4_K/F32/Q6_K/
  IQ4_NL/Q3_K/IQ3_S), either accepts with `kernel_missing`
  naming IQ4_XS/IQ4_NL/Q3_K/IQ3_S (+Q5_K/Q8_0 if still
  undispatched) or rejects naming the first structural fence
  the 65L hybrid breaks (e.g. untied output, layer-kind
  pattern). Either verdict is the finding; a silent accept
  that hides IQ-class types fails this hypothesis. No 27B
  bytes are fetched — synthetic header from s683 metadata.
- H3 (s681 real Qwen4 header accepts, named): the s114
  validator, extended for the real-file deltas (split GGUF
  form, no `qwen4exp.feed_forward_length`, flat [8192] HC
  norms, separate ffn_gate/up_exps, BF16 HC/indexer/
  ssm_beta_alpha, IQ4_NL PLE table [128,160003584], Q8_0
  non-expert matvec), accepts the real header inventory
  (shard 1 metadata from disk + shard 2/3 tensor tables from
  the s442/s683 inventory, reconstructed as a synthetic
  header — shards 2/3 weights are NOT downloaded) and reports
  `kernel_missing` naming BF16/IQ4_NL (+Q8_0/Q5_K if still
  undispatched). Full-file run stays gated on s442 shards.
- H4 (no regression, no silent loosening): synthetic s106
  (11/11) and s114 (53/53) case suites still pass after the
  extensions, plus new cases: each newly-accepted real form
  has a mutated twin that still rejects named (wrong dims,
  ambiguous fused+separate, unknown type id, BF16 where F32
  norm is required). Zero silent accepts.
- H5 (dispatch truth): `kernel_missing` reflects the shipped
  engine's actual dispatch surface today (checked against
  `engine-v20-residue/` sources), not the s106/s114-era
  assumption — if Q5_K/Q8_0 kernels have landed since, they
  leave the missing list with the evidence cited; if not,
  they stay named. The validator never claims a kernel
  exists because a type is common.
