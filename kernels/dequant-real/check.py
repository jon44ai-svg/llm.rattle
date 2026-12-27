#!/usr/bin/env python3
"""Diff Rattle stdout vs oracle stdout: row dots within 1e-5 rel of
the f64 oracle (and report diff vs the op-mirroring f32seq), w0/w255
exact-ish, tensor directory fields equal."""
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent


def parse(text: str) -> dict:
    rows, tensors = {}, {}
    for line in text.splitlines():
        m = re.match(r"row (\S+) (\d+) (.*)", line)
        if m:
            rows[(m.group(1), int(m.group(2)))] = dict(
                kv.split("=") for kv in m.group(3).split() if "=" in kv)
        m = re.match(r"tensor (\S+) (.*)", line)
        if m:
            tensors[m.group(1)] = m.group(2)
    return {"rows": rows, "tensors": tensors}


def main() -> int:
    oracle = parse((HERE / "oracle.txt").read_text())
    rattle = parse((HERE / "rattle.txt").read_text())
    ok = True
    for name, fields in oracle["tensors"].items():
        # oracle: type=Q4_K dims=(1024, 2048); rattle: type=12 dims=1024,2048
        grab = lambda s, k: re.search(rf"{k}=(\S+)", s).group(1)  # noqa: E731
        o_dims = re.search(r"dims=\((\d+), (\d+)\)", fields)
        same = (grab(fields, "abs_offset")
                == grab(rattle["tensors"][name], "abs_offset")
                and grab(fields, "bytes")
                == grab(rattle["tensors"][name], "bytes")
                and f"{o_dims.group(1)},{o_dims.group(2)}"
                == grab(rattle["tensors"][name], "dims"))
        print(f"tensor {name}: oracle[{fields}] rattle[{rattle['tensors'][name]}] "
              f"match={same}")
        ok &= bool(same)
    for key, o in sorted(oracle["rows"].items()):
        r = rattle["rows"].get(key)
        if r is None or "rattle" not in r:
            print(f"row {key}: MISSING in rattle output")
            ok = False
            continue
        rv, f64, f32s = float(r["rattle"]), float(o["f64"]), float(o["f32seq"])
        rel64 = abs(rv - f64) / abs(f64)
        rel32 = abs(rv - f32s) / abs(f32s)
        w_ok = (abs(float(r["w0"]) - float(o["w0"])) <= 1e-9
                and abs(float(r["w255"]) - float(o["w255"])) <= 1e-9)
        bits_ok = r.get("rattle_bits") == o.get("f32seq_bits")
        good = rel64 <= 1e-5 and w_ok and bits_ok
        ok &= good
        print(f"row {key[0]} {key[1]}: rattle={rv:.9e} f64={f64:.9e} "
              f"rel_vs_f64={rel64:.3e} rel_vs_f32seq={rel32:.3e} "
              f"w0/w255_match={w_ok} bits_match={bits_ok} "
              f"{'OK' if good else 'FAIL'}")
    print("CHECK", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
