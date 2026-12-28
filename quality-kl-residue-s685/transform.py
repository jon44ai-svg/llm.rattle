#!/usr/bin/env python3
"""s685: v20 + residue -> full-logits --score dump copies.
s630 transform shape, positions 16..47, anchor-asserted."""
import pathlib, shutil
HERE = pathlib.Path(__file__).parent
for name, src in [("v20", "engine-v20-vnni"), ("residue", "engine-v20-residue")]:
    s = (HERE.parent / src / "engine.rt").read_text()
    anchor = """                println!("score pos={} tok={} target={} nll={:.6} top1={}",
                         pos, tok_id, target, nll, am);
"""
    assert s.count(anchor) == 1, (name, s.count(anchor))
    fmt16 = " ".join(["{:.6}"] * 16)
    args16 = ", ".join(f"logits[base + {i}]" for i in range(16))
    dump = anchor + f"""                // s685 KL parity: full raw logits pos 16..47.
                if pos >= 16 && pos <= 47 {{
                    println!("klpos pos={{}} lse={{:.6}} mx={{:.6}} vocab={{}}",
                             pos, mx + denom.ln(), mx, vocab);
                    let mut base = 0;
                    while base + 16 <= vocab {{
                        println!("L {{}} {{}} {fmt16}",
                                 pos, base, {args16});
                        base += 16;
                    }}
                    while base < vocab {{
                        println!("L1 {{}} {{}} {{:.6}}", pos, base,
                                 logits[base]);
                        base += 1;
                    }}
                }}
"""
    dst = pathlib.Path(f"/tmp/kl-s685/{name}")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(HERE.parent / src, dst,
                    ignore=shutil.ignore_patterns("*.log", "__pycache__"))
    (dst / "engine.rt").write_text(s.replace(anchor, dump))
    print("wrote", dst / "engine.rt")
