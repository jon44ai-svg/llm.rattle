# q8k-tail-proved — proved integer tail of Q8_K quantize (s622)

Transplant of `quantize_block`'s clamp + bsums loops
(crates/q8k-quantize, s445) into a proved crate:
`quantize_tail(v: &[i32]) -> (Vec<i8>, Vec<i16>)` requires
length 256 and every v_j >= -127 — the f32 head's exact obligation
(s174 Thm 1 product bound; no lower clamp in the engine) — and
ensures pointwise qs_j = clamp127(v_j), AllQ8 qs, BsumsOf qs
bsums, in the proved consumers' vocabulary (q4k-block/q6k-block).

Not proved here: the f32 head (max/iscale/nearest_int), blocked on
f32 spec lemmas (s238 paper-only; S622.md H3). The shipped engine
stays unproved; foreign-code composition is s121's blocker.
Hypotheses + checked: S622.md. Oracle: `oracle.py --check`.
