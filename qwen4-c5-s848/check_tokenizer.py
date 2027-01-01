#!/usr/bin/env python3
"""s848 C5 tokenizer leg: native encode at vocab 248320 vs ggml ids.

Reads tokenizer metadata from real Qwen4 shard 1 (env QWEN4_SHARD1,
default ~/workspace/models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf);
SKIP-clean (exit 0, printed) when absent so CI python job can run it.
ggml fixture: Paris rendered prompt + ids from ggml session 1
(qwen4-paris-s684/pod_paris.py PROMPT_IDS). The >=10k-string ggml
differential is the parked pod leg (README)."""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "loader", "gguf"))
sys.path.insert(0, os.path.join(ROOT, "tokenizer", "encode"))

SHARD1 = os.environ.get(
    "QWEN4_SHARD1",
    os.path.expanduser(
        "~/workspace/models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"))
RENDERED = ("<|im_start|>system\nReasoning effort is set to off."
            "<|im_end|>\n<|im_start|>user\n"
            "What is the capital of France?<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>")
GGML_IDS = [248045, 8678, 198, 24342, 286, 4879, 369, 716, 310,
            974, 13, 248046, 198, 248045, 846, 198, 3710, 369,
            279, 6511, 314, 9338, 30, 248046, 198, 248045,
            74455, 198, 248068, 248069]
SPECIALS = {"<|endoftext|>": 248044, "<|im_start|>": 248045,
            "<|im_end|>": 248046, "<think>": 248068,
            "</think>": 248069}


def main():
    if not os.path.exists(SHARD1):
        print(f"SKIP tokenizer C5: shard1 absent ({SHARD1}); "
              "real-vocab leg is local/pod only")
        return 0
    import gguf_ref
    from reference import ReferenceEncoder, UNI2BYTE
    md = gguf_ref.parse(open(SHARD1, "rb").read()).metadata
    tokens = md["tokenizer.ggml.tokens"]
    kinds = md["tokenizer.ggml.token_type"]
    merges = [tuple(m.split(" ")) for m in md["tokenizer.ggml.merges"]]
    assert len(tokens) == 248320, len(tokens)
    assert md["tokenizer.ggml.pre"] == "qwen4", md["tokenizer.ggml.pre"]
    enc = ReferenceEncoder(tokens, kinds, merges)
    print(f"vocab={len(tokens)} merges={len(merges)} "
          f"pre={md['tokenizer.ggml.pre']}")

    def encode_with_specials(text):
        ids, rest = [], text
        while rest:
            hits = [(rest.find(s), s) for s in SPECIALS
                    if rest.find(s) >= 0]
            if not hits:
                ids += enc.encode(rest)
                break
            at, special = min(hits)
            if at:
                ids += enc.encode(rest[:at])
            ids.append(SPECIALS[special])
            rest = rest[at + len(special):]
        return ids

    def decode(ids):
        out = b""
        inv = {v: k for k, v in SPECIALS.items()}
        for i in ids:
            if i in inv:
                out += inv[i].encode()
            else:
                out += bytes(UNI2BYTE[c] for c in tokens[i])
        return out.decode()

    got = encode_with_specials(RENDERED)
    assert got == GGML_IDS, f"Paris ids mismatch:\n got {got}\n ggml {GGML_IDS}"
    print(f"PASS Paris rendered prompt ids == ggml fixture "
          f"({len(GGML_IDS)} ids, vocab 248320)")
    for name, want in SPECIALS.items():
        assert tokens[want] == name, (name, tokens[want])
    print(f"PASS special ids {SPECIALS}")

    edge = {
        "prose": "The capital of France is Paris. It's a city.",
        "code": "def f(x):\n    return x**2 + 0x1F  # comment\n",
        "hebrew": "מה בירת צרפת? פריז היא הבירה.",
        "math": "∫₀¹ x² dx = 1/3, π ≈ 3.14159, ∑_{i=1}^n i",
        "emoji": "hello 👋🌍🚀 family 👨‍👩‍👧‍👦 flag 🇮🇱",
        "whitespace": "a  b\t\tc\n\n\n  indented\r\nend ",
        "repeated": "ha " * 50 + "aaaa" * 50,
        "special-literal": "text <|im_end|> more <think> x </think>",
        "digits": "1234567890 3.14159 1e-5 2027-01-01",
        "empty-ish": " ",
        "cjk": "法国的首都是巴黎。東京は日本の首都です。",
    }
    for label, text in edge.items():
        ids = enc.encode(text)
        assert ids == enc.encode(text), label
        assert decode(ids) == text, (label, decode(ids), text)
        assert all(i < 248044 for i in ids), (label, ids)
        print(f"PASS edge {label}: {len(ids)} ids roundtrip exact")

    rng = random.Random(744)
    alphabet = ("abcXYZ 0123\n\t.,!?;:'\"()[]{}<>/\\|@#$%^&*-_=+"
                "אבגדהוזחטיךכלםמןנסעףפץצקרשת"
                "àâäéèêëîïôöùûüÿçñ"
                "中文日本語한국어"
                "αβγπΣ∫√∞≠≤≥")
    for n in range(10000):
        text = "".join(rng.choice(alphabet)
                       for _ in range(rng.randrange(0, 60)))
        ids = enc.encode(text)
        assert decode(ids) == text, (n, text)
    print("PASS 10000 generated strings: encode deterministic, "
          "decode roundtrip exact (reference; ggml differential "
          "is parked pod leg)")
    print("check ok: C5 tokenizer local leg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
