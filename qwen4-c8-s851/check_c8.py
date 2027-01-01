#!/usr/bin/env python3
"""C8 (s851) local gates. Known-answer dequant hashes were verified
bitwise vs a locally compiled ggml oracle (dequantize_row_*) on
64 seeded blocks/type; CI replays 16 blocks/type against the hash.
IQ1_M random-scale blocks can be NaN (payload differs, value NaN
both sides) so its fixture scale is pinned sane."""
import hashlib
import json
import math
import os
import random
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iq_kernels as iq  # noqa: E402
import qwen35  # noqa: E402
import requant_probe  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
HASHES = {23: "dc99c18fe617c5694e4d6f4bfadf5e3daab466252e72cf9e9df62c1db8eb7b06",
          19: "0d284d5f125480cc840a0dbd9d7a97e08342a8e3c1be7c9d7607f4dc1e55457a",
          29: "2459bb11e91e68b68efe9cea97ae73fe714c4766ca8dc85013aecf3bbebcacc8",
          16: "21b890e70a88f66a018b909381f342bd70c0595f22152d23e1db9cad5281aa19",
          18: "d23bf8615b56d2390e669648bd550ea85168307fc5e09ac98146c46bedbe8a78"}
IQ1M_SCALES = bytes.fromhex("12f0340115006720")  # packed d=f16(0.01)


def blocks(tid, nb=16):
    rng = random.Random(851000 + tid)
    bb = iq.REGISTRY[tid][2]
    data = bytearray(rng.randbytes(bb * nb))
    for b in range(nb):
        if tid == 29:
            data[b * bb + 48:b * bb + 56] = IQ1M_SCALES
        else:
            data[b * bb:b * bb + 2] = struct.pack(
                "<e", rng.uniform(0.001, 0.05))
    return bytes(data)


def main():
    n = 0
    for tid, want in HASHES.items():
        vals = iq.dequant_row(tid, blocks(tid), 4096)
        got = hashlib.sha256(
            b"".join(struct.pack("<f", v) for v in vals)).hexdigest()
        assert got == want, (tid, got)
        assert all(math.isfinite(v) for v in vals)
        n += 1
    # matvec vs f64 oracle
    rng = random.Random(7)
    for tid in HASHES:
        data = blocks(tid, 4) * 3
        x = [rng.gauss(0, 0.1) for _ in range(1024)]
        y = iq.matvec(tid, data, 3, 1024, x)
        for r in range(3):
            w = iq.dequant_row(tid, data[r * len(data) // 3:
                                         (r + 1) * len(data) // 3], 1024)
            ref = sum(wi * xi for wi, xi in zip(w, x))
            assert abs(y[r] - ref) <= 1e-3 * max(1.0, abs(ref)), (tid, r)
        n += 1
    # named rejects: undispatched + unknown + bad shape
    for tid, blk in [(14, bytes(210)), (17, bytes(74)), (99, bytes(8))]:
        try:
            iq.dequant_block(tid, blk)
            raise AssertionError(tid)
        except iq.NamedReject as e:
            assert "no dispatch" in str(e) or "unknown" in str(e)
        n += 1
    try:
        iq.matvec(23, bytes(136), 1, 512, [0.0] * 512)
        raise AssertionError("shape")
    except iq.NamedReject:
        n += 1
    # qwen35 validator accept + rejects
    v = qwen35.validate_qwen35(qwen35.build_fixture())
    assert (v["linear"], v["full"], v["layers"]) == (18, 6, 24), v
    n += 1
    for kw in [dict(arch="qwen4exp"), dict(arch="llama"),
               dict(drop_ssm=True), dict(nextn=1),
               dict(output_type=14)]:
        try:
            qwen35.validate_qwen35(qwen35.build_fixture(**kw))
            raise AssertionError(kw)
        except iq.NamedReject:
            n += 1
    # requant probe: gate verdicts (kill expected, see README H3)
    res = requant_probe.probe()
    for name, r in res.items():
        print(f"requant {name}: meanKL={r['mean_kl']:.4f} "
              f"flips={r['flip_rate']:.3f} {r['gate']}")
        assert r["gate"].startswith("FAIL"), (name, r)
        n += 1
    # manifests: complete + totals + gated status
    m = json.load(open(os.path.join(HERE, "manifests.json")))
    assert "no download" in m["status"]
    for p in m["proposals"]:
        assert len(p["revision"]) == 40
        assert p["total_bytes"] == sum(f["size"] for f in p["files"])
        assert all(len(f["sha256"]) == 64 for f in p["files"])
        n += 1
    print(f"check_c8 PASS {n}/{n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
