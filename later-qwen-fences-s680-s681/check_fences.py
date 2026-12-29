#!/usr/bin/env python3
"""s680/s681 gate: real later-Qwen header inventories vs validators.

Metadata only: fixture.json carries metadata + tensor inventory
(name/dims/type) for Qwen3.5-0.8B (real local file), Qwen3.8-27B
and Qwen4-35B-A3B (s683 GH Actions range headers, PR #378). No
weights are read or downloaded. If the real Qwen3.5-0.8B / Qwen4
shard-1 files exist locally, their sha256 + header are also checked
directly (skipped cleanly in CI, where they do not exist).
Run: python3 -I later-qwen-fences-s680-s681/check_fences.py
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "loader-qwen35"))
sys.path.insert(0, os.path.join(ROOT, "loader-qwen4"))
import qwen35_validate as q35  # noqa: E402
import qwen4_validate as q4  # noqa: E402

EXPECT = {
    "qwen35-0.8b-real": dict(
        validator=q35, block_count=24, n_layer=24, n_nextn=0,
        embedding_length=1024, vocab=248320, tied_embeddings=True,
        tokenizer_pre="qwen35",
        quant_types=("Q4_K", "Q5_K", "Q6_K", "Q8_0"),
        kernel_missing=("Q5_K", "Q8_0")),
    "qwen38-27b-s683": dict(
        validator=q35, block_count=65, n_layer=64, n_nextn=1,
        embedding_length=5120, vocab=248320, tied_embeddings=False,
        tokenizer_pre="qwen35",
        quant_types=("IQ3_S", "IQ4_NL", "IQ4_XS", "Q3_K", "Q4_K",
                     "Q5_K", "Q6_K", "Q8_0"),
        kernel_missing=("IQ3_S", "IQ4_NL", "IQ4_XS", "Q3_K", "Q5_K",
                        "Q8_0")),
    "qwen4-35b-a3b-s683": dict(
        validator=q4, block_count=40, n_layer=40, n_nextn=0,
        embedding_length=2048, vocab=248320, tied_embeddings=False,
        tokenizer_pre="qwen4", feed_forward_length=0,
        expert_count=256, expert_used_count=8, ple_layer=1,
        split_count=3, split_tensors=882,
        quant_types=("BF16", "IQ4_NL", "Q4_K", "Q8_0"),
        kernel_missing=("BF16", "IQ4_NL", "Q8_0")),
}

LOCAL = [
    ("~/workspace/models/Qwen3.5-0.8B-Q4_K_M.gguf",
     "bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517",
     q35, "accept"),
    ("~/workspace/models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
     "3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c",
     q4, "split inventory incomplete: 0 of 882"),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    fixture = json.load(open(os.path.join(HERE, "fixture.json")))
    assert fixture["schema"] == "later-qwen-header-fixture/1"
    for model in fixture["models"]:
        exp = dict(EXPECT[model["label"]])
        validator = exp.pop("validator")
        cfg = validator.validate_inventory(
            model["metadata"],
            [(t["name"], t["dims"], t["type"]) for t in model["tensors"]])
        for k, want in exp.items():
            got = getattr(cfg, k)
            assert got == want, f"{model['label']} {k}={got!r} want {want!r}"
        print(f"PASS {model['label']}: {len(model['tensors'])} tensors "
              f"quant={cfg.quant_types} kernel_missing={cfg.kernel_missing}")
    for path, want_sha, validator, verdict in LOCAL:
        path = os.path.expanduser(path)
        if not os.path.exists(path):
            print(f"SKIP local {os.path.basename(path)} (not present)")
            continue
        got = sha256(path)
        assert got == want_sha, f"{path} sha256 {got} != {want_sha}"
        if verdict == "accept":
            cfg = validator.validate_file(path)
            print(f"PASS local {os.path.basename(path)} sha256+header "
                  f"kernel_missing={cfg.kernel_missing}")
        else:
            try:
                validator.validate_file(path)
            except validator.Qwen4Error as e:
                assert verdict in str(e), str(e)
                print(f"PASS local {os.path.basename(path)} sha256 + "
                      f"named incomplete-split reject")
            else:
                raise AssertionError("lone shard silently accepted")
    print("s680/s681 fences gate: PASS [VM t1, metadata only]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
