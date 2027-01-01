#!/usr/bin/env python3
"""Bytes/token vs measured BW ceiling for decode bench reports (s750).

Report layer beside the vendored bench harness (never edit
bench/harness/harness.py, CLAUDE rule 14): reads a bench-result/1 JSON
whose manifest carries a `roofline` block (unknown top-level manifest
keys survive normalize_manifest into the embedded manifest) and emits
one line per decode shape x target:

  bw-ceiling [VM EPYC-9D25 t1] shape=pp128-tg128 target=shipped
    ctx~192 bytes/token=434,793,472 (434.8 MB) median=22.17 tok/s
    eff=9.64 GB/s ceiling=22.00 GB/s (measured, s785...) roof=50.60
    tok/s pct_of_ceiling=43.8%

Bytes/token = weight_bytes_per_token + kv_bytes_per_ctx_token *
mean_ctx, mean_ctx = depth + pp + tg/2 (KV grows during decode;
s785 convention). Per-target KV override via
roofline.kv_bytes_per_ctx_token_by_target (e.g. ggml f16 KV = half of
ours f32). Weight/KV bytes come from tools/roofline.py MODEL.gguf
(s785); measured BW must be same host+threads, DRAM-sized buffer.

No cross-machine ratios: if measured_bw_host != result host, or BW is
absent, the line still prints (every decode report carries it) with
bytes/token + effective GB/s and an explicit refusal instead of
% of ceiling / roof tok/s.

Usage:
  decode_bw_report.py result.json [--json] [--append-md FILE]
      [--weight-bytes N] [--kv-bytes-per-ctx N]
      [--bw-gbs X] [--bw-host SLUG]
Exit 0 ok; 2 = no roofline inputs / not a bench-result/1 / no decode
shape (a decode report without the line is a loud error, not silence).
"""
import argparse, json, sys
from pathlib import Path

DECODE_METRICS = {"tg", "decode", "tg128"}

def is_decode_shape(shape):
    if int(shape.get("tg") or 0) > 0:
        return True
    return str(shape.get("metric") or "").lower() in DECODE_METRICS

def mean_ctx(shape):
    return (float(shape.get("depth") or 0) + float(shape.get("pp") or 0)
            + float(shape.get("tg") or 0) / 2.0)

def bw_lines(result, overrides=None):
    """List of dicts, one per decode shape x target (A/A arm excluded)."""
    if result.get("schema") != "bench-result/1":
        raise ValueError(f"not bench-result/1: schema={result.get('schema')!r}")
    roof = dict((result.get("manifest") or {}).get("roofline") or {})
    roof.update({k: v for k, v in (overrides or {}).items() if v is not None})
    weight = roof.get("weight_bytes_per_token")
    if not weight or float(weight) <= 0:
        raise ValueError("roofline.weight_bytes_per_token missing/>0 required "
                         "(manifest roofline block or --weight-bytes; "
                         "get it from tools/roofline.py MODEL.gguf)")
    kv_default = float(roof.get("kv_bytes_per_ctx_token") or 0)
    kv_by_target = roof.get("kv_bytes_per_ctx_token_by_target") or {}
    bw = roof.get("measured_bw_gbs")
    bw = float(bw) if bw else None
    bw_host = roof.get("measured_bw_host")
    host = result.get("host") or (result.get("environment") or {}).get("host")
    ceiling_ok = bw is not None and bw_host is not None and bw_host == host
    if bw is None:
        refusal = "ceiling not measured on this host (no measured_bw_gbs)"
    elif bw_host != host:
        refusal = (f"ceiling refused: BW host {bw_host!r} != result host "
                   f"{host!r} (no cross-machine ratios)")
    else:
        refusal = None
    lines = []
    for sname, s in (result.get("shapes") or {}).items():
        shape = s.get("shape") or {"name": sname}
        if not is_decode_shape(shape):
            continue
        ctx = mean_ctx(shape)
        for name, e in (s.get("targets") or {}).items():
            if name.endswith("__aa"):
                continue
            kv = float(kv_by_target.get(name, kv_default))
            bpt = float(weight) + kv * ctx
            median = float(e["median"])
            eff = median * bpt / 1e9
            lines.append({
                "machine": result.get("machine"), "shape": sname,
                "target": name, "mean_ctx": ctx,
                "bytes_per_token": bpt, "median_tok_s": median,
                "eff_gbs": eff,
                "measured_bw_gbs": bw if ceiling_ok else None,
                "measured_bw_provenance": roof.get("measured_bw_provenance"),
                "roof_tok_s": (bw * 1e9 / bpt) if ceiling_ok else None,
                "pct_of_ceiling": (100.0 * eff / bw) if ceiling_ok else None,
                "refusal": refusal,
            })
    if not lines:
        raise ValueError("no decode shape (tg>0 or metric tg/decode) in result; "
                         "nothing to report")
    return lines

def format_line(l):
    head = (f"bw-ceiling {l['machine']} shape={l['shape']} "
            f"target={l['target']} ctx~{l['mean_ctx']:g} "
            f"bytes/token={l['bytes_per_token']:,.0f} "
            f"({l['bytes_per_token']/1e6:.1f} MB) "
            f"median={l['median_tok_s']:.4g} tok/s eff={l['eff_gbs']:.2f} GB/s")
    if l["refusal"]:
        return head + f" | {l['refusal']}"
    prov = f" ({l['measured_bw_provenance']})" if l["measured_bw_provenance"] else ""
    return (head + f" ceiling={l['measured_bw_gbs']:.2f} GB/s measured{prov} "
            f"roof={l['roof_tok_s']:.2f} tok/s "
            f"pct_of_ceiling={l['pct_of_ceiling']:.1f}%")

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("result")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--append-md", metavar="FILE",
                    help="also append lines to this summary file")
    ap.add_argument("--weight-bytes", type=float)
    ap.add_argument("--kv-bytes-per-ctx", type=float)
    ap.add_argument("--bw-gbs", type=float)
    ap.add_argument("--bw-host")
    a = ap.parse_args(argv)
    try:
        result = json.loads(Path(a.result).read_text(encoding="utf-8"))
        lines = bw_lines(result, {
            "weight_bytes_per_token": a.weight_bytes,
            "kv_bytes_per_ctx_token": a.kv_bytes_per_ctx,
            "measured_bw_gbs": a.bw_gbs,
            "measured_bw_host": a.bw_host,
        })
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    text = "\n".join(format_line(l) for l in lines)
    print(json.dumps(lines, indent=2) if a.json else text)
    if a.append_md:
        with open(a.append_md, "a", encoding="utf-8") as f:
            f.write("\n" + text + "\n")
    return 0

if __name__ == "__main__":
    sys.exit(main())
