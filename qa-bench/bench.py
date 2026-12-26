#!/usr/bin/env python3
"""Parse q4k-asm maddubs bench lines into Gelem/s and GB/s, asm vs scalar.

Input line format (new integer format from the main.rt harness fix,
2026-12-26 overnight round 0; bench f64 removed, integer best_ns):

    maddubs {variant} elements=N best_ns=N checksum=N

e.g.
    maddubs scalar elements=16777216 best_ns=1048576 checksum=-284922
    maddubs asm    elements=16777216 best_ns=524288  checksum=-284922

Math (decimal units):
    Gelem/s = elements / best_ns          (1 elem/ns == 1 Gelem/s)
    GB/s    = 2 * elements / best_ns      (2 bytes/elem streamed: u8 + i8;
                                           1 byte/ns == 1 GB/s)

Caveats this tool prints with every table:
  * 2 B/elem is bytes *streamed by the stage-A maddubs bench* (unpacked
    u8/i8 arrays), not Q4_K block bytes (144 B / 256 elem = 0.5625 B/elem).
    Do not compare this GB/s directly with ggml Q4_K GB/s; compare
    Gelem/s (ggml Q4_K ~11.5 GB/s on the VM ~= 20.4 Gelem/s, per
    crate-design-asm.md section 4).
  * Cache-resident benches flatter streamed GB/s; elements count and
    hardware must be reported alongside (see model_bench_template.md).
  * Checksums must match across variants on identical input; a mismatch
    means the faster number is not computing the same thing.

Usage:
    python3 bench.py bench-output.log [more.log ...]
    cat bench-output.log | python3 bench.py
    python3 bench.py --json bench-output.log
    python3 bench.py --self-test
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass

BYTES_PER_ELEM = 2  # u8 (unpacked nibble) + i8 (activation)

LINE_RE = re.compile(
    r"^maddubs\s+(?P<variant>\S+)\s+"
    r"elements=(?P<elements>\d+)\s+"
    r"best_ns=(?P<best_ns>\d+)\s+"
    r"checksum=(?P<checksum>-?\d+)\s*$"
)


@dataclass
class BenchResult:
    variant: str
    elements: int
    best_ns: int
    checksum: int

    @property
    def gelem_s(self) -> float:
        return self.elements / self.best_ns

    @property
    def gb_s(self) -> float:
        return BYTES_PER_ELEM * self.elements / self.best_ns


def parse_lines(lines) -> tuple[list[BenchResult], list[str]]:
    """Return (results, malformed_maddubs_lines). Non-maddubs lines ignored."""
    results: list[BenchResult] = []
    malformed: list[str] = []
    for raw in lines:
        line = raw.strip()
        if not line.startswith("maddubs"):
            continue
        m = LINE_RE.match(line)
        if m is None:
            malformed.append(line)
            continue
        r = BenchResult(
            variant=m.group("variant"),
            elements=int(m.group("elements")),
            best_ns=int(m.group("best_ns")),
            checksum=int(m.group("checksum")),
        )
        if r.elements <= 0 or r.best_ns <= 0:
            malformed.append(line + "  [elements/best_ns must be > 0]")
            continue
        results.append(r)
    return results, malformed


def best_per_variant(results: list[BenchResult]) -> list[BenchResult]:
    """Keep the fastest (min best_ns) run per variant, preserving first-seen order."""
    best: dict[str, BenchResult] = {}
    order: list[str] = []
    for r in results:
        if r.variant not in best:
            best[r.variant] = r
            order.append(r.variant)
        elif r.best_ns < best[r.variant].best_ns:
            best[r.variant] = r
    return [best[v] for v in order]


def render_table(rows: list[BenchResult]) -> str:
    scalar = next((r for r in rows if r.variant == "scalar"), None)
    checksums = {r.checksum for r in rows}
    elements_set = {r.elements for r in rows}

    out = []
    out.append("| variant | elements | best_ns | Gelem/s | GB/s (2 B/elem) | vs scalar | checksum |")
    out.append("|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        if scalar is None:
            vs = "n/a (no scalar)"
        elif r is scalar:
            vs = "1.00x"
        else:
            vs = f"{r.gelem_s / scalar.gelem_s:.2f}x"
        out.append(
            f"| {r.variant} | {r.elements:,} | {r.best_ns:,} | "
            f"{r.gelem_s:.3f} | {r.gb_s:.3f} | {vs} | {r.checksum} |"
        )
    out.append("")
    if len(checksums) == 1:
        out.append(f"Checksum: MATCH across variants ({rows[0].checksum}).")
    else:
        out.append(
            "Checksum: MISMATCH across variants "
            f"({sorted(checksums)}) — faster variant is NOT computing the "
            "same result; do not quote its speed."
        )
    if len(elements_set) > 1:
        out.append(
            f"WARNING: variants ran different element counts {sorted(elements_set)}; "
            "Gelem/s is still comparable, checksum comparison is not."
        )
    if scalar is None:
        out.append("WARNING: no 'scalar' variant found; speedup column unavailable.")
    out.append(
        "Note: GB/s counts 2 B/elem streamed (u8+i8, stage-A unpacked bench), "
        "not Q4_K 0.5625 B/elem. Compare Gelem/s vs ggml (~20.4 Gelem/s "
        "VM equivalent), not GB/s vs ggml GB/s. Cache-resident input "
        "flatters streamed GB/s — report elements + hardware with numbers."
    )
    return "\n".join(out)


def to_json(rows: list[BenchResult], malformed: list[str]) -> str:
    scalar = next((r for r in rows if r.variant == "scalar"), None)
    payload = {
        "schema": "llm-rattle.maddubs-bench/1",
        "bytes_per_elem": BYTES_PER_ELEM,
        "results": [
            {
                **asdict(r),
                "gelem_s": round(r.gelem_s, 6),
                "gb_s": round(r.gb_s, 6),
                "speedup_vs_scalar": (
                    round(r.gelem_s / scalar.gelem_s, 6) if scalar else None
                ),
            }
            for r in rows
        ],
        "checksum_match": len({r.checksum for r in rows}) == 1 if rows else None,
        "malformed_lines": malformed,
    }
    return json.dumps(payload, indent=2)


SELF_TEST_LINES = [
    "some unrelated log line",
    "maddubs scalar elements=16777216 best_ns=1048576 checksum=-284922",
    "maddubs asm elements=16777216 best_ns=524288 checksum=-284922",
    "maddubs asm elements=16777216 best_ns=600000 checksum=-284922",  # slower dup, dropped
    "maddubs broken elements=abc best_ns=1 checksum=0",
]


def self_test() -> int:
    results, malformed = parse_lines(SELF_TEST_LINES)
    rows = best_per_variant(results)
    assert len(rows) == 2, rows
    scalar, asm = rows
    # 16777216 / 1048576 = 16 elem/ns = 16 Gelem/s; GB/s = 32.
    assert scalar.gelem_s == 16.0 and scalar.gb_s == 32.0, scalar
    assert asm.gelem_s == 32.0 and asm.gb_s == 64.0, asm
    assert asm.best_ns == 524288  # fastest duplicate kept
    assert len(malformed) == 1, malformed
    print(render_table(rows))
    print()
    print(f"self-test OK (1 malformed line correctly rejected: {malformed[0]!r})")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="*", help="bench output files (default: stdin)")
    ap.add_argument("--json", action="store_true", help="emit JSON instead of table")
    ap.add_argument("--self-test", action="store_true", help="run synthetic-line test")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    lines: list[str] = []
    if args.files:
        for path in args.files:
            with open(path, encoding="utf-8", errors="replace") as f:
                lines.extend(f)
    else:
        lines = sys.stdin.readlines()

    results, malformed = parse_lines(lines)
    if not results:
        print(
            "No 'maddubs {variant} elements=N best_ns=N checksum=N' lines found.",
            file=sys.stderr,
        )
        for m in malformed:
            print(f"  malformed: {m}", file=sys.stderr)
        return 1

    rows = best_per_variant(results)
    if args.json:
        print(to_json(rows, malformed))
    else:
        print(render_table(rows))
        for m in malformed:
            print(f"WARNING malformed maddubs line ignored: {m}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
