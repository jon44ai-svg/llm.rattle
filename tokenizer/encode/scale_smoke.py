#!/usr/bin/env python3
"""Scale smoke (not part of check_diff.py): build an encoder with
151,936 symbols (the padded Qwen3 embedding-row count from
DESIGN.md section 1) and ~75k merges, to check that symbol/pair
sorting and binary search behave and time sanely at real-vocab
scale. Symbols/merges are synthetic filler, not Qwen3's: filler
symbol i is "x<i>", merge i is ("x<i>", "a") -> "x<i>a", plus the
256 byte symbols and a hello/world chain so encode does real work.

Run: python3 scale_smoke.py   (build first: ./build.sh)
"""
import os
import subprocess
import tempfile
import time

from reference import BYTE2UNI, NORMAL, CONTROL

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(HERE, "tokenizer_encode")
TARGET_VOCAB = 151936


def main():
    symbols = [BYTE2UNI[b] for b in range(256)]
    kinds = [NORMAL] * 256
    merges = [("h", "e"), ("he", "l"), ("hel", "l"), ("hell", "o"),
              ("Ġ", "w"), ("Ġw", "o"), ("Ġwo", "r"), ("Ġwor", "l"),
              ("Ġworl", "d")]
    for a, b in merges:
        if a + b not in symbols:
            symbols.append(a + b)
            kinds.append(NORMAL)
    filler = 0
    while len(symbols) + 2 <= TARGET_VOCAB - 2:
        a = f"x{filler}"
        symbols.append(a)
        kinds.append(NORMAL)
        symbols.append(a + "a")
        kinds.append(NORMAL)
        merges.append((a, "a"))
        filler += 1
    while len(symbols) < TARGET_VOCAB - 2:
        symbols.append(f"pad{len(symbols)}")
        kinds.append(NORMAL)
    symbols += ["<|im_start|>", "<|im_end|>"]
    kinds += [CONTROL, CONTROL]
    im_start, im_end = len(symbols) - 2, len(symbols) - 1
    print(f"vocab={len(symbols)} merges={len(merges)}")

    texts = ["hello world", "hello hello hello", "a" * 5000,
             "!" * 5000, "the quick brown fox " * 50]
    with tempfile.TemporaryDirectory() as tmp:
        vp = os.path.join(tmp, "vocab.txt")
        with open(vp, "w", encoding="utf-8") as f:
            for kind, s in zip(kinds, symbols):
                f.write(f"{kind}\t{s}\n")
        mp = os.path.join(tmp, "merges.txt")
        with open(mp, "w", encoding="utf-8") as f:
            for a, b in merges:
                f.write(f"{a} {b}\n")
        tp = os.path.join(tmp, "texts.hex")
        with open(tp, "w", encoding="utf-8") as f:
            for t in texts:
                f.write(t.encode().hex() + "\n")
        t0 = time.perf_counter()
        proc = subprocess.run(
            [BIN, vp, mp, tp, str(im_start), str(im_end)],
            capture_output=True, text=True, encoding="utf-8")
        dt = time.perf_counter() - t0
    assert proc.returncode == 0, proc.stderr
    lines = proc.stdout.splitlines()
    print(lines[0])
    print("enc hello world:", lines[2])
    print(f"build+encode {len(texts)} texts: {dt:.2f}s")
    # hello, Ġworld must be single ids each.
    ids = lines[2].split("ids=")[1].split(",")
    assert len(ids) == 2, ids
    print("PASS")


if __name__ == "__main__":
    main()
