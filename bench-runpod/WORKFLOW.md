# runpod-bench — manual GitHub Actions bench on a Runpod CPU pod

`.github/workflows/runpod-bench.yml` rents one Runpod CPU pod, runs the
paired rattle (engine-v17) vs ggml (llama.cpp b13368) bench on it with
an in-run A/A noise check, uploads the results, and always deletes the
pod. It is the unattended form of the s309 probe procedure
(`bench-runpod/README.md`, `rp_bench.py`).

**Every run spends Jon's Runpod money.** The workflow is manual only
(`workflow_dispatch`): no schedule, no push or PR trigger. Add one only
if Jon asks for it.

## One-time setup: the secret

Repository **Settings → Secrets and variables → Actions → New repository
secret**, name `RUNPOD_API_KEY`, value a Runpod API key (Runpod console →
Settings → API Keys). The key needs pod read/write (create, get, list,
exec, delete). It is passed only to the steps that call the Runpod API,
never to the pod and never logged, and it must never be committed. The
first step fails, before any pod exists, if the secret is missing.

## Starting a run

Actions → **runpod-bench** → **Run workflow**, pick the branch, keep or
change the inputs, Run. Or: `gh workflow run runpod-bench.yml -f rounds=15`.

| input | default | meaning |
|---|---|---|
| `cpu_flavor` | `cpu3c` | Runpod CPU flavor (`cpu3c`, `cpu5c`, `cpu3g`, `cpu5g`) |
| `vcpu` | `8` | vCPUs; on cpu3c 8 vCPU = 4 physical cores, both SMT threads reserved |
| `threads` | `1` | sections; pinned one thread per physical core, SMT siblings only past that (labelled SMT). t1 is the default (Jon 2026-12-27): engine-v17 is single-threaded, so `1,2,4` adds ggml-only t2/t4 sections that measure host noise and ggml scaling, not rattle |
| `rounds` | `15` | interleaved rounds per section, order rotated (5..40) |
| `preflight_rounds` | `5` | ggml A/A rounds at the highest t before the bench; a noisy host stops here (0 = skip) |
| `aa_gate_pct` | `3` | max A/A paired-ratio IQR % for a quotable run (s309 OUT rule) |
| `noisy_host` | `fail` | `fail`: stop at the noisy preflight and fail the run; `flag`: finish, mark NOT QUOTABLE |
| `hypotheses` | `bench-runpod/hypotheses/cpu3c-8-t1-eu-ro-1.md` | hypotheses file, committed before the run; its `config:` line must match the inputs |
| `max_minutes` | `40` | hard cap on the bench (15..90); the pod also ends itself 10 min after it |
| `max_hourly_usd` | `0.60` | the run deletes the pod and stops if its hourly cost is higher |
| `data_center` | `EU-RO-1` | Runpod data center id (Jon 2026-12-28: pinned, because both probes got AVX-512 EPYC 9655-class hosts there and the first unpinned run got an AVX2-only EPYC 7713 in US-CA-2); empty lets the scheduler pick. If EU-RO-1 has no cpu3c stock, create fails before any spend; rerun later or pick another data center (and a hypotheses file for it) |

## Cost

Prices from the Runpod catalog on 2026-12-27: cpu3c $0.03/vCPU/hr,
cpu5c $0.035, cpu3g $0.04, cpu5g $0.046. Default cpu3c 8 vCPU = **$0.24/hr**.

A default (t1) run is expected to take about 13-16 minutes of pod
time (pod start + setup ~4-5 min: downloads, Open Rattle fetch, engine
build; preflight ~1.5 min; t1 section ~8 min), so **about $0.05-0.065**.
Adding `threads=1,2,4` adds ~5 min (~$0.02) for the ggml-only t2/t4
sections. The cap bounds any run at 40 min = **$0.16**; if every GitHub
cleanup failed, the pod's own self-destruct timer still ends it at
50 min = $0.20. A noisy host with `noisy_host=fail` stops after the
preflight, around 6-7 minutes (~$0.03). The job summary prints the pod's actual lifetime and cost.
These run times are estimates from the two probes, not measured runs of
this workflow.

## What one run does

1. Validates inputs, the secret and the hypotheses file (no spend yet).
2. Creates one SECURE CPU pod, image `runpod/base:3.1.1-ubuntu2404`,
   20 GB disk, named `rattle-bench-<run id>-<attempt>`. Its container's
   main process is `sleep <cap + 10 min>` with restart policy `NEVER` and
   `terminateOnExit`, so the pod terminates itself even if GitHub never
   reaches a cleanup step; `stopAt` is a second backstop.
3. Through the REST v2 exec call (no SSH, no public port), fetches the
   triggering commit of this public repo on the pod and starts
   `bench-runpod/pod_bench.py` detached. The pod never sees a secret.
4. `pod_bench.py`: machine report (CPU model, SIMD flags, cgroup quota,
   cpuset, SMT siblings); downloads and sha256-checks the compiler zip,
   model and llama.cpp b13368; builds engine-v17 unproved `-O3` (gate:
   zero simplify notes); Paris QA gate; preflight ggml A/A; then per
   thread count one untimed warm-up per contender and `rounds` rotated
   rounds with per-run `/proc/stat` steal (the preflight runs at the
   highest requested t, so at t1 by default). t1 runs v17 A, v17 A2, ggml
   G, ggml G2 (v17 A/A, ggml A/A, paired rattle/ggml); t>1 runs ggml G,
   G2 only, because engine-v17 is single-threaded.
5. The runner follows the log, stops the bench at the cap, downloads
   `/root/out` in sha256-checked base64 chunks, deletes the pod and
   confirms the 404. A separate `cleanup` job deletes any pod with this
   run's exact name, so a timed-out or cancelled bench job is still
   cleaned up.
6. `report.py` writes `report.md` (job summary + artifact): run facts,
   throughput, paired ratios, the hypotheses copied verbatim, and
   `## Hypotheses checked` with each row's measured value and
   held / failed / inconclusive.
7. Artifact `runpod-bench-<run id>-<attempt>` (90 days): `results.json`,
   `report.md`, `bench.log`, `build.log`, `qa.txt`, `lscpu.txt`,
   `pod.json`, and every run's raw output under `runs/`.

The run fails (red) on a noisy host (`noisy_host=fail`), a correctness
gate (QA, gen_sha `6f9867799d6f`, simplify notes, a run with rc != 0),
a setup failure, or hitting the cap. The artifact is uploaded either way.

## Reading the numbers (s309 lessons + first run)

- The rattle/ggml ratio compares only **within one CPU ISA class**. On
  AVX-512 EPYC 9655-class hosts it was 0.46 pp / 0.65 tg; on an AVX2-only
  EPYC 7713 (first workflow run, `runs/2026-12-27-52161328594/`) ggml
  fell back to its haswell backend and the ratio was 0.565 / 0.754. The
  report prints the CPU model, AVX-512 flag and ggml backend, and warns
  (job annotation + report line) when the CPU doesn't match the
  hypotheses file's `expect_cpu` regex.

- Quote only same-pod **paired ratios** (rattle/ggml at t1), labelled
  `[runpod-<flavor>-<vcpu> tN]`. Absolutes never compare across pods,
  hosts, CPU SKUs or machines; the two probes moved absolutes 13-31%
  while the ratio moved under 0.5%.
- Steal stays 0% in a container even when runs slow 10x, so it is not a
  gate. The A/A IQR is the gate.
- One quiet pod proves little; a lane decision needs several runs on
  different hosts.
- Decode caveat as in bench-fair5: engine decode runs at ctx 128-254
  after pp128, llama-bench tg128 at depth 0.

## Hypotheses (CLAUDE.md rule 12)

Before a run: write `bench-runpod/hypotheses/<name>.md` with a
`config: cpu=<flavor> vcpu=<n> threads=<list> [dc=<data center>]` line,
an optional `expect_cpu: <regex>` line, and a `## Hypotheses`
table (`| id | metric | expect | why |`, expect `<= x`, `>= x`, `< x`,
`> x` or `lo..hi`), commit it, and pass its path as `hypotheses`. The
workflow refuses to create a pod if the file is missing, has no known
metric, or its config does not match the inputs. Metrics:
`ratio_t1_pp`, `ratio_t1_tg` (and `_iqr`), `aa_iqr_max`,
`aa_iqr_t<N>_pp|tg`, `preflight_aa_iqr_max`, `v17_pp|tg_t1`,
`ggml_pp|tg_t<N>`, `ggml_scaling_pp|tg_t<N>`, `collapsed_runs`,
`steal_max_pct`.

After a run: copy `report.md` from the artifact into the experiment's
write-up (`bench-runpod/runs/<date>-<run id>/README.md`) and fill the
"what it changes" column. Never edit the
hypotheses file a run used; a new question gets a new file.

## Tests

`python3 -I bench-runpod/test_runpod_bench.py` (in the CI `python` job)
runs the controller against a local mock of the Runpod API (create body,
cost refusal, wait, poll, chunked fetch, delete by id and by name), the
pod script's pinning and statistics, and the report. Not covered
offline: the real Runpod API and a real pod; the self-destruct
(`terminateOnExit`) backstop has not yet been seen to fire.
