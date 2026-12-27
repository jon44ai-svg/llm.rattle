# runpod-bench run 52161328594 — cpu3c 8 vCPU, t1 (2026-12-27)

First run of `.github/workflows/runpod-bench.yml`, dispatched by Jon on
`main` @ `dae637d1` (2026-12-27 19:41 UTC). Inputs: defaults
(cpu3c, 8 vCPU, threads `1`, 15 rounds, preflight 5, A/A gate 3%,
noisy_host fail) except `max_minutes` 30; data center unpinned.
Hypotheses: `bench-runpod/hypotheses/cpu3c-8-t1.md`, committed before
the run. Run: https://github.com/jon44ai-svg/llm.rattle/actions/runs/52161328594

Source of these numbers: the job log (the per-run JSON lines the
controller streams from the pod, kept here as `runs.jsonl`); the
artifact itself was not downloaded. Every number is
**[runpod-cpu3c-8 t1]** on this one host.

## Verdict

QUOTABLE (paired ratios only): all gates passed, A/A IQR max 2.82%.
But the host was an **AMD EPYC 7713 (Zen 3, AVX2, no AVX-512)**, so ggml
ran `libggml-cpu-haswell.so`, and the rattle/ggml ratio does **not**
compare with the s309 probes (AVX-512 EPYC 9655 / 9655P, ggml zen4
backend). Follow-up (Jon 2026-12-28 00:25 IST): default data center
pinned to EU-RO-1, and the report now warns when the CPU differs from
the hypotheses' `expect_cpu`.

## Machine and run facts

- Pod `m9zvzhi18vacj4` (`rattle-bench-52161328594-1`), SECURE, **US-CA-2**,
  $0.24/hr. Created 19:41:22 UTC, deleted 19:52:45 UTC (DELETE 204,
  404 confirmed; cleanup job found nothing left). Lifetime ~11.4 min,
  **~$0.046**.
- CPU AMD EPYC 7713 64-Core; cpuset `20,30,61,77,148,158,189,205` =
  4 physical cores × 2 SMT siblings; `cpu.max` `max 100000` (no quota);
  kernel 6.8.0-149-generic. t1 pinned to cpu20.
- Assets: compiler zip, model and llama b13368 tarball sha256 OK;
  engine-v17 unproved build, zero simplify notes.
- Gates: Paris QA gen_sha `1b5d1aac0789`; bench gen_sha `6f9867799d6f`
  on all 32 v17 runs; every run rc=0; 0 collapsed runs; steal 0.000%.
- Host loadavg (host-wide) 112-160 during t1, median 133.
- Timeline: exec ready 19:41:44, setup done + QA 19:42:24, preflight
  19:42:24-19:43:53, t1 section 19:43:53-19:52:35 (8.7 min; median run
  wall 8.9 s v17, 7.4 s ggml).

## Results [runpod-cpu3c-8 t1], tok/s median (min-max), 15 rounds

| contender | pp128 | tg128 / decode |
|---|---|---|
| v17 A | 52.58 (50.80-53.04) | 24.75 (23.55-25.15) |
| v17 A2 | 52.39 (51.53-52.85) | 24.67 (23.93-25.05) |
| ggml G (haswell) | 92.72 (84.40-93.28) | 32.80 (31.90-33.39) |
| ggml G2 (haswell) | 93.00 (91.37-93.55) | 32.66 (31.97-33.51) |

Paired per-round ratio, median / IQR % of median:

| pair | pp128 | decode |
|---|---|---|
| preflight ggml G2/G (5 rounds) | 0.9985 / 0.52% | 1.0023 / 0.83% |
| v17 A2/A | 0.9947 / 0.75% | 0.9960 / 1.27% |
| ggml G2/G | 1.0019 / 0.96% | 1.0000 / 2.82% |
| **rattle/ggml A/G** | **0.5647 / 1.45%** | **0.7544 / 4.30%** |

Decode caveat as in bench-fair5 (engine decode ctx 128-254 vs tg128 at
depth 0). Do not compare absolutes with the probes, the VM or each other.

## Hypotheses

| id | metric | expect | why |
|---|---|---|---|
| H1 | ratio_t1_pp | 0.44..0.48 | rattle/ggml pp128 [runpod-cpu3c t1] was 0.463 and 0.461 on two hosts with different CPU SKUs; paired same-pod ratios transferred while absolutes moved 13-31% |
| H2 | ratio_t1_tg | 0.62..0.68 | rattle/ggml decode [runpod-cpu3c t1] was 0.650 and 0.652; decode is bandwidth bound, so ±3% is the band I'd still call "the same" |
| H3 | aa_iqr_t1_pp | <= 3 | t1 pp is the quietest row: pod 1 1.38%, pod 2 3.99% (v17 A/A); one pinned core should feel shared-host noise least. Coin flip whether it passes |
| H4 | aa_iqr_t1_tg | > 3 | decode A/A was 1.30% on the quiet host but 7.74% on the noisy one, and noise tracked host loadavg; I expect a typical cpu3c host to trip the gate on decode (inferred from 2 pods) |
| H5 | steal_max_pct | <= 0.1 | steal was 0.000% on every run of both pods, even when runs slowed 10x: in a container steal is not a contention signal, which is why the A/A gate exists |

(Copied verbatim from `bench-runpod/hypotheses/cpu3c-8-t1.md`.)

## Hypotheses checked

| id | predicted | measured [runpod-cpu3c-8 t1] | result | what it changes |
|---|---|---|---|---|
| H1 | ratio_t1_pp 0.44..0.48 | 0.5647 | failed | The ratio held across two AVX-512 Zen 5 hosts but not onto a Zen 3 AVX2 host: ggml lost more than rattle without AVX-512 (ggml pp t1 ~93 here vs 208-245 on the probes; v17 ~53 vs 98-112). Belief dropped: "ratios transfer between hosts" becomes "ratios transfer within one ISA class". Gate: data center pinned to EU-RO-1 and the report warns on a CPU that doesn't match `expect_cpu`. |
| H2 | ratio_t1_tg 0.62..0.68 | 0.7544 | failed | Same cause as H1. Also a lead, not a claim: rattle's portable SIMD loses less on AVX2 than ggml does, so its gap to ggml on AVX-512 hosts is partly ISA; a kernel row could target AVX-512 specifically (to weigh against the board's existing AVX-512/VNNI rows). |
| H3 | aa_iqr_t1_pp <= 3 | 0.75% (v17), 0.96% (ggml) | held | t1 pp was quiet again (2 of 3 hosts now). Keeps the 3% gate as is. |
| H4 | aa_iqr_t1_tg > 3 | 1.27% (v17), 2.82% (ggml) | failed | This host was quiet on decode despite loadavg 112-160, so loadavg alone does not predict noise (s309 lesson 2 was inferred from 2 pods; now 1 of 3 hosts was noisy). The A/A gate stays the only lane gate. |
| H5 | steal_max_pct <= 0.1 | 0.000% | held | No change: steal stays uninformative inside the container. |
