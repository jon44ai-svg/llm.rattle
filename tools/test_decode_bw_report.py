#!/usr/bin/env python3
"""Tests for tools/decode_bw_report.py (s750). Run: python3 -m pytest
tools/test_decode_bw_report.py -q  (or plain python3, self-running)."""
import importlib.util, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod
bw = _load("decode_bw_report", ROOT / "tools/decode_bw_report.py")
harness = _load("harness", ROOT / "bench/harness/harness.py")

ROOF = {"weight_bytes_per_token": 390753280, "kv_bytes_per_ctx_token": 229376,
        "kv_bytes_per_ctx_token_by_target": {"ggml": 114688},
        "measured_bw_gbs": 22.0, "measured_bw_host": "EPYC-9D25",
        "measured_bw_provenance": "s785 [VM EPYC-9D25 t1]"}

def result(host="EPYC-9D25", roof=ROOF):
    return {"schema": "bench-result/1", "machine": f"[VM {host} t1]",
            "host": host, "manifest": {"roofline": roof},
            "shapes": {
                "pp128": {"shape": {"name": "pp128", "pp": 128, "tg": 0},
                          "targets": {"shipped": {"median": 100.0}}},
                "pp128-tg128": {
                    "shape": {"name": "pp128-tg128", "pp": 128, "tg": 128},
                    "targets": {"shipped": {"median": 22.17},
                                "shipped__aa": {"median": 22.0},
                                "ggml": {"median": 20.35}}}}}

def test_h1_roofline_block_survives_vendored_harness():
    m = harness.normalize_manifest({
        "schema": "bench-manifest/1", "machine": "[VM t1]",
        "allow_no_hypotheses": True, "roofline": ROOF,
        "shapes": [{"name": "pp128-tg128", "pp": 128, "tg": 128}],
        "baseline": "shipped",
        "targets": [{"name": n, "adapter": "generic", "command": ["true"]}
                    for n in ("shipped", "ggml")]})
    assert m["roofline"] == ROOF

def test_h2_s785_arithmetic_exact():
    lines = {l["target"]: l for l in bw.bw_lines(result())}
    s = lines["shipped"]
    assert s["mean_ctx"] == 192
    assert s["bytes_per_token"] == 434793472
    assert abs(s["roof_tok_s"] - 50.60) < 0.01
    assert abs(s["eff_gbs"] - 9.64) < 0.01
    assert abs(s["pct_of_ceiling"] - 43.8) < 0.1
    # ggml f16 KV override: fewer bytes/token, credited in eff GB/s
    assert lines["ggml"]["bytes_per_token"] == 390753280 + 114688 * 192
    assert "pct_of_ceiling=43.8%" in bw.format_line(s)
    assert "[VM EPYC-9D25 t1]" in bw.format_line(s)

def test_h3_cross_host_and_missing_bw_refused_not_silent():
    cross = bw.bw_lines(result(host="EPYC-9D64"))[0]
    assert cross["pct_of_ceiling"] is None and cross["roof_tok_s"] is None
    assert "no cross-machine ratios" in bw.format_line(cross)
    assert cross["eff_gbs"] > 0  # bytes/token + eff still reported
    roof = {k: v for k, v in ROOF.items() if not k.startswith("measured_bw")}
    missing = bw.bw_lines(result(roof=roof))[0]
    assert "ceiling not measured on this host" in bw.format_line(missing)

def test_h4_prefill_only_and_aa_excluded_and_loud_errors():
    names = [(l["shape"], l["target"]) for l in bw.bw_lines(result())]
    assert names == [("pp128-tg128", "shipped"), ("pp128-tg128", "ggml")]
    for bad in ({"schema": "nope"},
                {**result(), "manifest": {}},
                {**result(), "shapes": {"pp128": result()["shapes"]["pp128"]}}):
        try:
            bw.bw_lines(bad); raise AssertionError("should have raised")
        except ValueError:
            pass

if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print(f"ok {name}")
    print("4/4 passed")
