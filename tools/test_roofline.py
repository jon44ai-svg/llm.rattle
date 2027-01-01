#!/usr/bin/env python3
"""Tests for tools/roofline.py KV accounting (s777). Run:
python3 -m pytest tools/test_roofline.py -q (or plain python3)."""
import importlib.util, struct, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("roofline", ROOT / "tools/roofline.py")
roof = importlib.util.module_from_spec(spec); spec.loader.exec_module(roof)

W = 390_753_280  # Qwen3-0.6B Q4_K_M weight bytes/token (s785)

def test_s785_config_exact():
    # 28 layers x 8 kv-heads x 128 head_dim x 2 (K+V) = 57,344 elems
    assert roof.kv_bytes_per_ctx_token(28, 8, 128, "f32") == 229_376
    assert roof.kv_bytes_per_ctx_token(28, 8, 128, "f16") == 114_688
    assert roof.kv_bytes_per_ctx_token(28, 8, 128, "q8") == 60_928  # 34/32 B/elem

def test_budget_table_s777():
    per = {kv: roof.kv_bytes_per_ctx_token(28, 8, 128, kv)
           for kv in ("f32", "f16", "q8")}
    expect = {  # ctx -> kv -> (total bytes/token, roof tok/s @22 GB/s)
        4096: {"f32": (1_330_277_376, 16.54), "f16": (860_515_328, 25.57),
               "q8": (640_314_368, 34.36)},
        8192: {"f32": (2_269_801_472, 9.69), "f16": (1_330_277_376, 16.54),
               "q8": (889_875_456, 24.72)},
        32768: {"f32": (7_906_946_048, 2.78), "f16": (4_148_849_664, 5.30),
                "q8": (2_387_241_984, 9.22)}}
    for ctx, by_kv in expect.items():
        for kv, (total, roof_tok_s) in by_kv.items():
            assert W + per[kv] * ctx == total
            assert abs(22e9 / total - roof_tok_s) < 0.01
    # ceiling ratios: q8 vs f32 at 32k, q8 vs f16 at 4k
    assert abs((W + per["f32"] * 32768) / (W + per["q8"] * 32768) - 3.312) < 0.001
    assert abs((W + per["f16"] * 4096) / (W + per["q8"] * 4096) - 1.344) < 0.001

def _gguf(path):
    """Minimal GGUF: qwen3 meta + one F32 tensor of W/4 elems."""
    def s(x): return struct.pack("<Q", len(x)) + x.encode()
    meta = [(b"general.architecture", 8, s("qwen3")),
            (b"qwen3.block_count", 4, struct.pack("<I", 28)),
            (b"qwen3.attention.head_count_kv", 4, struct.pack("<I", 8)),
            (b"qwen3.attention.key_length", 4, struct.pack("<I", 128))]
    out = b"GGUF" + struct.pack("<IQQ", 3, 1, len(meta))
    for k, t, v in meta:
        out += s(k.decode()) + struct.pack("<I", t) + v
    out += s("token_embd.weight") + struct.pack("<I", 1)
    out += struct.pack("<Q", W // 4) + struct.pack("<IQ", 0, 0)
    Path(path).write_bytes(out)

def test_cli_q8_end_to_end():
    with tempfile.TemporaryDirectory() as d:
        model = f"{d}/m.gguf"; _gguf(model)
        r = subprocess.run([sys.executable, str(ROOT / "tools/roofline.py"),
                            model, "--kv", "q8", "--ctx", "4096,32768",
                            "--bw-gbs", "22.0"], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        assert "KV bytes/token: 60,928 B per ctx token (q8)" in r.stdout
        assert "ctx=4096" in r.stdout and "640,314,368" in r.stdout
        assert "34.36 tok/s" in r.stdout and "9.22 tok/s" in r.stdout

if __name__ == "__main__":
    test_s785_config_exact(); test_budget_table_s777(); test_cli_q8_end_to_end()
    print("test_roofline: 3 passed")
