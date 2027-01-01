# s750 — bytes/token vs measured BW ceiling in every decode bench report

Builds on s785 roofline evidence (`docs/ROOFLINE-S785.md` +
`tools/roofline.py`, branch `jewel/night-s785-roofline` at time of
writing): Qwen3-0.6B Q4_K_M weight bytes/token 390,753,280 B, KV f32
229,376 B per ctx token (f16 half), measured single-core DRAM read BW
21.3–22.0 GB/s [VM EPYC-9D25 t1] (2 GiB buffer; 256 MiB was
L3-inflated and discarded). s785's stated next step is this row: wire
bytes/token, effective GB/s and % of same-host measured BW into every
decode bench report.

Constraint: `bench/harness/harness.py` is vendored byte-identical
(CLAUDE rule 14: fix upstream, re-vendor, never edit the copy), so the
smallest change is a report layer beside it, not inside it:
`tools/decode_bw_report.py` reads a `bench-result/1` JSON plus a
`roofline` block in the manifest (unknown top-level manifest keys
survive `normalize_manifest` into the embedded manifest — verified by
test), and prints/appends one BW-ceiling line per decode shape ×
target. No engine/KV/qwen4/proved change; accounting only, exactness
untouched.

## Hypotheses (pre-registered 2027-01-01, before implementation/example)

- H1: a manifest `roofline` block survives the vendored harness into
  `result["manifest"]` unchanged, so no harness edit is needed.
  Pass/fail: unit test through `normalize_manifest`.
- H2: example arithmetic reproduces s785 exactly [VM EPYC-9D25 t1]:
  pp128+tg128 (mean ctx192), f32 KV bytes/token = 390,753,280 +
  229,376×192 = 434,793,472 B; at measured 22.0 GB/s the roof is
  50.60 tok/s; a 22.17 tok/s decode median ⇒ 9.64 GB/s effective =
  43.8% of ceiling. (22.17 is s785's s648 number used purely as an
  arithmetic input here, not a claim about this host.)
- H3: cross-host guard: if the measured-BW host ≠ result host, the
  report prints bytes/token + effective GB/s but refuses % of
  ceiling / roof tok/s (no cross-machine ratios, CLAUDE 11/14);
  missing BW likewise prints an explicit "ceiling not measured on
  this host" instead of silently omitting the line — every decode
  report carries the line, honest when unmeasured.
- H4: prefill-only shapes (tg=0, metric pp) get no BW line; decode
  shapes (tg>0 or metric tg/decode) always do, A/A arm excluded.

Gate: hypotheses first; unit tests green; example labelled
[VM EPYC-9D25 t1]; no perf keep/kill claim (report row, ≥1.02 gate
n/a — nothing to keep or kill in the engine).

## Usage

Manifest gains (values from `tools/roofline.py MODEL.gguf` once s785
lands; BW measured same host+threads, DRAM-sized buffer):

```json
"roofline": {
  "weight_bytes_per_token": 390753280,
  "kv_bytes_per_ctx_token": 229376,
  "kv_bytes_per_ctx_token_by_target": {"ggml": 114688},
  "measured_bw_gbs": 22.0,
  "measured_bw_host": "EPYC-9D25",
  "measured_bw_provenance": "s785 2GiB read best-of-7 [VM EPYC-9D25 t1]"
}
```

Then after any harness run:

```sh
python3 tools/decode_bw_report.py result.json            # print lines
python3 tools/decode_bw_report.py result.json --append-md summary.md
python3 tools/decode_bw_report.py result.json --json     # machine-readable
# overrides when manifest lacks the block:
python3 tools/decode_bw_report.py result.json --weight-bytes N \
    --kv-bytes-per-ctx N --bw-gbs X --bw-host EPYC-9D25
```

Mean ctx for a shape = depth + pp + tg/2 (KV grows during decode;
s785's pp128/gen128 ⇒ ctx192 convention). Bytes/token =
weight + kv_per_ctx × mean_ctx, per-target KV override for arms with
different KV dtype (ours f32 vs ggml f16).

## Example [VM EPYC-9D25 t1] (s785 numbers as arithmetic inputs)

Synthetic bench-result/1, pp128-tg128, medians 22.17 / 20.35 tok/s
(s785 s648 medians, used only to check arithmetic — not a claim
about this host), ceiling 22.0 GB/s measured s785 same host:

```
bw-ceiling [VM EPYC-9D25 t1] shape=pp128-tg128 target=shipped ctx~192 bytes/token=434,793,472 (434.8 MB) median=22.17 tok/s eff=9.64 GB/s ceiling=22.00 GB/s measured (s785 2GiB read best-of-7 [VM EPYC-9D25 t1]) roof=50.60 tok/s pct_of_ceiling=43.8%
bw-ceiling [VM EPYC-9D25 t1] shape=pp128-tg128 target=ggml ctx~192 bytes/token=412,773,376 (412.8 MB) median=20.35 tok/s eff=8.40 GB/s ceiling=22.00 GB/s measured (s785 2GiB read best-of-7 [VM EPYC-9D25 t1]) roof=53.30 tok/s pct_of_ceiling=38.2%
```

Eff GB/s 9.64 / 8.40 match s785's table exactly; ggml's f16-KV
bytes/token is lower, so its roof tok/s is higher — credited, not
hidden. No cross-machine ratio anywhere: % only vs same-host BW.

## Hypotheses checked

- H1 HELD: `roofline` block survives `normalize_manifest` unchanged
  (test_h1); vendored harness untouched.
- H2 HELD exactly: 434,793,472 B/token, roof 50.60 tok/s, eff
  9.64 GB/s, 43.8% of ceiling [VM EPYC-9D25 t1] (test_h2 + example).
- H3 HELD: cross-host BW and missing BW both print bytes/token +
  eff GB/s with explicit refusal, no %/roof (test_h3).
- H4 HELD: pp-only shape and `__aa` arm produce no line; missing
  roofline inputs / no decode shape exit loud (test_h4).
- Tests: `tools/test_decode_bw_report.py` 4/4; vendored harness
  suite 25/25 OK re-run (untouched). No engine change, no perf claim.
- Remaining for full "every report" coverage: manifests add the
  `roofline` block (one-time, values from s785 `tools/roofline.py`)
  and BW is measured per bench host in-session; until then reports
  on unmeasured hosts carry the explicit refusal line by design.
