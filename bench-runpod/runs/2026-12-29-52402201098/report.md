# Runpod bench runpod-cpu3c-8 — run https://github.com/jon44ai-svg/llm.rattle/actions/runs/52402201098

**Verdict:** FAILED (3): preflight: host noisy (A/A IQR 16.86% > 3.0%); stopped before the full bench to save money

Every number is labelled with machine + threads. Absolutes never compare across pods, hosts or machines; only same-pod paired ratios transfer (s309 lesson 1).

## Run facts

- commit `6df10ae688d60a8196de39be1a6db65a2453ee81b23b9e8e82026fcd37f40751`; hypotheses `bench-runpod/hypotheses/cpu3c-8-t1-eu-ro-1-residue-b1.md`
- pod `pjdfva9nzpoxrr` `rattle-bench-52402201098-1`, $0.24/hr, dc EU-RO-1
- CPU AMD EPYC 9655P 96-Core Processor; cpuset [18, 24, 84, 89, 114, 120, 180, 185]; physical cores [[18, 114], [24, 120], [84, 180], [89, 185]]; cpu.max max 100000
- AVX-512F True; ggml backend n/a
- pins {"t1": {"cpus": "18", "smt": false}}
- engine.rt sha256 `b7cc1820c7cfedd3d1b2a214e6cbfbff2e0762cdd184ffbfa8111c859e8efef2`, binary `430457c2392e3575ad181e42f5d70681b75d2dd0b9ef9b89c023db61fc523c98`, simplify notes 3
- gates: QA Paris True (gen_sha 1b5d1aac0789), bench gen_sha None, rc!=0 runs None, A/A IQR max None% (gate None%), preflight 16.86%
- started 2026-12-28T22:48:01Z finished 2026-12-28T22:49:52Z, loadavg start `465.04 241.42 154.64 535/10921 75` end `519.32 333.40 198.30 526/11511 862`

## Hypotheses

| id | metric | expect | why |
|---|---|---|---|
| H1 | ratio_t1_pp | 0.55..0.72 | GH Actions 0.713 scaled by v17 VM->Runpod AVX-512 ratio drop |
| H2 | ratio_t1_tg | 0.85..1.05 | GH Actions decode 1.0785 scaled likewise; decode may still lead ggml |
| H3 | aa_iqr_t1_pp | <= 3 | quotable gate |
| H4 | aa_iqr_t1_tg | <= 3 | quotable gate |
| H5 | steal_max_pct | <= 0.1 | 0.000% on all prior pods |

## Hypotheses checked

| id | metric | predicted | measured | result | what it changes |
|---|---|---|---|---|---|
| H1 | ratio_t1_pp | 0.55..0.72 | n/a [runpod-cpu3c-8 t1] | inconclusive (not measured) | (to fill in when the run is read) |
| H2 | ratio_t1_tg | 0.85..1.05 | n/a [runpod-cpu3c-8 tg] | inconclusive (not measured) | (to fill in when the run is read) |
| H3 | aa_iqr_t1_pp | <= 3 | n/a [runpod-cpu3c-8 t1] | inconclusive (not measured) | (to fill in when the run is read) |
| H4 | aa_iqr_t1_tg | <= 3 | n/a [runpod-cpu3c-8 tg] | inconclusive (not measured) | (to fill in when the run is read) |
| H5 | steal_max_pct | <= 0.1 | n/a  | inconclusive (not measured) | (to fill in when the run is read) |

<details><summary>All metrics</summary>

```json
{
 "aa_iqr_max": null,
 "preflight_aa_iqr_max": 16.86
}
```
</details>
