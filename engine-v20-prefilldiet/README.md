# engine-v20-prefilldiet (CANDIDATE s675+s601, NOT shipped)

(Row renumbered s672->s675: s671/s672/s673 were taken by
sibling W-next workers while this ran; profile s673.)

Candidate only — NO promotion (Jon's call). Copy of shipped
`engine-v20-vnni` (s416, rollback `engine-v19-kvauto-decode2`);
shipped dir untouched. Foreign-C VNNI TUs UNPROVED (oracle/
gen_sha gates, not proof), as shipped.

Mechanism (lane01 P1-03+P1-04, absorbs s569 transpose):
quantize once token-major `qs[T][cols]+ad[T][blocks]+
bsums[T][blocks][16]` and share the same act buffers across
Q/K/V and gate/up; bsums pass through the TU ABI
(`vnni_prefill_matmat_bs`, NULL-bsums old entry kept); the
ActsT column-major scatter + per-matmat scalar untranspose +
fresh zero-filled allocs + in-TU scalar bsum recompute are
deleted on the VNNI prefill path. Portable fallback keeps
ActsT (quantized only when some tensor in the group cannot
take the TU path). Notebook rule 11: this engine-method
change would need a notebook update, but the Colab worker
owns `notebooks/` in W-next — notebook sync is OWED to the
Colab worker, not done here.

## Hypotheses

Written before any build/bench run of this candidate.

- H1 identity [VM t1]: BIT-identical — pp128/gen128 gen_sha
  `6f9867799d6f` in all `--vnni` modes, f16 auto
  `4a9dee8c4031`, Paris all modes, check.py ALL PASS. Why:
  same `quantize_block` outputs, bsums are by construction
  the exact i16 sums of each 16 qs the TU used to recompute,
  epilogue order untouched; only data movement changes.
- H2 prefill [VM t1]: paired interleaved pp128 candidate/
  shipped median **1.06–1.18x**. Why: lane01 prior — act
  round-trip 5–15% + bsum recompute 1–5% of post-VNNI
  prefill; deleting both (37M scalar copies + zero-fill +
  bsum adds per pp128) should land in that band. Kill line:
  paired <1.02x, or residue share <3% per profile priors ⇒
  archive candidate, keep ActsT (paired 1.02–1.06 = park
  honestly as below prediction, Jon decides).
- H3 decode [VM t1]: paired decode median 0.98–1.02x
  (decode path untouched; any move is load noise).
- H4 load/RSS [VM]: no regression beyond noise; act scratch
  allocated once per chunk at widest cols (qs chunk*max_cols
  + bsums/ad), replacing per-matmat allocs; record only.
- Load gate: loadavg >= 2 at bench time ⇒ paired interleaved
  ratios only, absolutes unquotable, or honest park if
  ratios are incoherent (range straddling 1.0 widely).

## Hypotheses checked

- H1 held: check.py ALL PASS [VM t1] — gen_sha
  `6f9867799d6f` all five --vnni modes, f16 auto
  `4a9dee8c4031`, Paris all modes. TU micro
  (test_bsums.c): bsums-ABI vs recompute BITWISE 28/28
  (Q4+Q6 x T in 1..128 incl. pad rungs 3/5/6/7/35/37),
  adversarial corrupted bsum moves output 28/28 (ABI is
  really consumed). Build 1,091,216 B, same 3 simplify
  notes as shipped.
- H2 held (paired, contended): pp128/gen128 run2 median
  **1.0767x** range 1.0296–1.1883, 7/7 rounds >1.02
  [VM t1, loadavg 3.35->2.17, absolutes unquotable];
  pp512/gen8 median 1.0717x range 0.8207–1.1824 (5 rounds);
  first pp128 run median 1.2257x range 0.7381–2.5770 was
  steal-dominated (decode control median 1.186x on an
  untouched path) and is NOT quoted. Profile s673 prior:
  act-transpose+alloc 3.56% + TU bsum 0.46% of prefill
  (+ quantize scatter inside p_quant 6.43%) => deletable
  share ~4%+, above the 3% kill line; measured ~1.07x is
  consistent. Kill gate not triggered.
- H3 held within noise: decode paired median 0.9653x
  range 0.6178–1.0848 run2 (path untouched; steal noise).
- H4 held: auto RSS end 662,904 KB vs shipped ~662,468 KB
  (check.py Paris run), load medians 2.98 vs 2.81s run2
  contended — no regression beyond noise.
- Verdict: candidate parked for Jon, NO promotion.
  Quiet/Actions paired rerun owed before any promotion
  claim; notebook sync owed to Colab worker (rule 11).
  Full logs: results.txt.
