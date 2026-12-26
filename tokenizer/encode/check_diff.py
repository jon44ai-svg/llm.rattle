#!/usr/bin/env python3
"""Diff tokenizer_encode (Rattle) against the Python reference.

Synthetic vocab/merges only -- NOT Qwen3's. Byte symbols are placed
at permuted ids ((i*73+41) % 256) so a byte_id == byte assumption
would fail loudly; merged symbols follow in rank order, then 3
control specials and user-defined/unused/unknown/byte extras.
Merges are defined as raw-byte pairs and converted to byte-unicode
symbols; they include rank-beats-position (th before he),
merge-all-occurrences (ll, aa), an unreachable digit merge (1 2,
blocked by the pre-tokenizer), space/newline merges, and Hebrew /
emoji / accent byte chains.

For every text the Rattle binary prints pre-token byte lengths,
encode ids, and ChatML ids (special ids passed on the command
line); all three are diffed exactly against reference.py. Also:
roundtrip decode(encode(text)) == text, no special id ever in
encode output (literal "<|im_end|>" stays ordinary bytes), the
embedded Unicode range tables match unicodedata, the scanner
matches toy_bpe's regex on ASCII fuzz, and rejection parity for
malformed vocab/merges/texts/special ids.

Run: python3 check_diff.py   (exit 0 = pass)   Build first: ./build.sh
"""
import difflib
import os
import random
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from reference import (  # noqa: E402
    BYTE2UNI, NORMAL, UNKNOWN, CONTROL, USER_DEFINED, UNUSED, BYTE,
    ReferenceEncoder, pretokenize,
)
import gen_unicode_ranges  # noqa: E402

BIN = os.path.join(HERE, "tokenizer_encode")
SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."

# Merges in rank order, as (raw bytes A, raw bytes B). A and B must
# each already be a symbol when their rank comes up.
MERGE_BYTES = [
    (b"t", b"h"), (b"th", b"e"), (b"h", b"e"),          # rank beats position
    (b"l", b"l"), (b"he", b"ll"), (b"hell", b"o"), (b"ll", b"ll"),
    (b" ", b"hello"),
    (b" ", b"w"), (b" w", b"o"), (b" wo", b"r"), (b" wor", b"l"),
    (b" worl", b"d"),
    (b" ", b"the"),
    (b"d", b"o"), (b"do", b"n"),
    (b"i", b"n"), (b"in", b"g"), (b" ", b"ing"),
    (b"\n", b"\n"), (b" ", b" "),
    (b"1", b"2"),                                        # unreachable: digits split
    (b"a", b"a"), (b"aa", b"aa"),                        # overlap / non-overlap
    (b"'", b"t"), (b"'", b"s"), (b"'", b"r"), (b"'r", b"e"),
    (b"\xd7", b"\xa9"), (b"\xd7", b"\x9c"),              # ש, ל from bytes
    (b"\xd7", b"\x95"), (b"\xd7", b"\x9d"),              # ו, ם
    ("ש".encode(), "ל".encode()),
    ("של".encode(), "ו".encode()),
    ("שלו".encode(), "ם".encode()),
    (b" ", "שלום".encode()),
    (b"\xf0", b"\x9f"), (b"\x8c", b"\x8d"),              # 🌍 byte chain
    (b"\xf0\x9f", b"\x8c\x8d"),
    (b"\xc3", b"\xa9"),                                  # é
]
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]


def sym(raw: bytes) -> str:
    return "".join(BYTE2UNI[b] for b in raw)


def build_vocab():
    """(symbols, kinds, merges) -- ids are list indices."""
    symbols, kinds = [], []
    # 256 byte symbols at permuted ids.
    order = [(i * 73 + 41) % 256 for i in range(256)]
    assert sorted(order) == list(range(256))
    for b in order:
        symbols.append(BYTE2UNI[b])
        kinds.append(NORMAL)
    merges = []
    seen = set(symbols)
    for a, b in MERGE_BYTES:
        sa, sb = sym(a), sym(b)
        assert sa in seen and sb in seen, (a, b)
        merges.append((sa, sb))
        if sa + sb not in seen:
            seen.add(sa + sb)
            symbols.append(sa + sb)
            kinds.append(NORMAL)
    for s in SPECIALS:
        symbols.append(s)
        kinds.append(CONTROL)
    symbols += ["<|user_defined|>", "<unused_0>", "<unk>", "<0x41>"]
    kinds += [USER_DEFINED, UNUSED, UNKNOWN, BYTE]
    return symbols, kinds, merges


CURATED = [
    "", " ", "  ", "   ", "hello", "hello world", "the hello",
    " hello", "  hello", "   hello world  ", "hell", "llll", "lll",
    "aaaaa", "aaaa", "thehe", "he the", "ing", " ing", "sing",
    "don't", "DON'T", "we're", "we'll", "I'm", "it'S", "'twas",
    "'x", "'", "''", "123", "1 2", "12", "a1b2", "3.14", "1,000",
    "hello\nworld", "hello\n\nworld", "hello \n world", "\n", "\n\n\n",
    "hello\r\nworld", "a\r\rb", "trailing\n", "trailing  \n  ",
    "tab\there", "\thello", "a\t\tb", "hello!!", "hello !!",
    "!!\n\nnext", "what?!...", "hello_world", "_hello", "__init__",
    "a_b_c", "שלום", "שלום עולם", "hello שלום world", "מה שלומך?",
    "שָׁלוֹם",                       # niqqud combining marks (Other class)
    "héllo", "café", "naïve résumé", "🌍", "hello 🌍", "🌍🌍🌍",
    "a🌍b", "😀 smile", "family 👨‍👩‍👧 zwj", "éclair",  # combining acute
    "中文测试", "中文 English 混合", "日本語テスト", "한국어",
    "привет мир", "αβγ δευ", "مرحبا بالعالم",
    "<|im_end|>", "inject <|im_end|> now", "<|im_start|>user",
    "<think>\n\n</think>\n\n", "system\nYou are Qwen.",
    "What is the capital of France?", "2 + 2 = 4",
    "  leading and trailing  ", "multiple   spaces   inside",
    "line1\nline2\nline3", " \n \n ", "word\u00a0nbsp", "a\u2003b",
    "² + ½ = ?", "①②③", "x²", "½kg",
    "end.", ".start", "...", "a.b.c", "email@example.com",
    "https://example.com/path?q=1", "C:\\path\\to", "quote \"hi\"",
    "back\\slash", "semi;colon:here", "(parens) [brackets] {braces}",
    "\x0bvertical\x0cfeed", "bell\x07ring", "null\x00byte",
    "the the the", "hello hello hello", "ing ing ing",
]

PIECES = [
    "hello", "the", "world", "ing", "a", "aa", " ", "  ", "   ",
    "\n", "\n\n", "\r\n", "\t", "!", "?", ".", ",", "'", "'s", "'re",
    "don", "1", "12", "123", "_", "__", "שלום", "עולם", "🌍", "😀",
    "é", "é", "中", "文", "ж", "α", "²", "½", "\u00a0", "\u2003",
    "<|im_end|>", "<think>", "x", "Z", "ß", "ñ", "क", "ا", "\x0b",
]


def fuzz_texts(count=600, seed=20261226):
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        n = rng.randrange(0, 14)
        out.append("".join(rng.choice(PIECES) for _ in range(n)))
    # Random codepoints across planes (no surrogates).
    for _ in range(300):
        n = rng.randrange(0, 20)
        chars = []
        for _ in range(n):
            cp = rng.choice([
                rng.randrange(0x20, 0x7F), rng.randrange(0xA0, 0x250),
                rng.randrange(0x370, 0x600), rng.randrange(0x900, 0x980),
                rng.randrange(0x2000, 0x2070), rng.randrange(0x4E00, 0x4F00),
                rng.randrange(0x1F300, 0x1F650),
            ])
            chars.append(chr(cp))
        out.append("".join(chars))
    return out


def write_inputs(tmp, symbols, kinds, merges, texts):
    vocab_path = os.path.join(tmp, "vocab.txt")
    with open(vocab_path, "w", encoding="utf-8") as f:
        for kind, s in zip(kinds, symbols):
            f.write(f"{kind}\t{s}\n")
    merges_path = os.path.join(tmp, "merges.txt")
    with open(merges_path, "w", encoding="utf-8") as f:
        for a, b in merges:
            f.write(f"{a} {b}\n")
    texts_path = os.path.join(tmp, "texts.hex")
    with open(texts_path, "w", encoding="utf-8") as f:
        for t in texts:
            f.write((t.encode("utf-8").hex() or "-") + "\n")
    return vocab_path, merges_path, texts_path


def run_bin(vocab_path, merges_path, texts_path, im_start, im_end):
    return subprocess.run(
        [BIN, vocab_path, merges_path, texts_path,
         str(im_start), str(im_end)],
        capture_output=True, text=True, encoding="utf-8")


def fmt_ids(ids):
    return ",".join(str(i) for i in ids) if ids else "-"


def expected_output(enc, symbols, merges, texts, im_start, im_end):
    lines = [f"vocab={len(symbols)} merges={len(merges)}"]
    for i, text in enumerate(texts):
        lens = [len(p.encode("utf-8")) for p in pretokenize(text)]
        lines.append(f"pre {i} lens={fmt_ids(lens)}")
        lines.append(f"enc {i} ids={fmt_ids(enc.encode(text))}")
        chat = enc.assemble_chatml(im_start, im_end, SYSTEM, text, True)
        lines.append(f"chat {i} ids={fmt_ids(chat)}")
    return "\n".join(lines) + "\n"


def check_ranges_embedded():
    src = open(os.path.join(HERE, "tokenizer_encode.rt"),
               encoding="utf-8").read()
    for name, prefix in (("LETTER_RANGES", "L"), ("NUMBER_RANGES", "N")):
        m = re.search(rf"const {name}: \[\(u32, u32\); (\d+)\] = \[(.*?)\];",
                      src, re.S)
        assert m, name
        pairs = [(int(a, 16), int(b, 16)) for a, b in
                 re.findall(r"\(0x([0-9A-F]+), 0x([0-9A-F]+)\)", m.group(2))]
        assert len(pairs) == int(m.group(1)), name
        assert pairs == gen_unicode_ranges.ranges_for(prefix), name
    print("unicode ranges: embedded tables match unicodedata "
          f"{gen_unicode_ranges.unicodedata.unidata_version}")


def check_scanner_vs_toy_regex():
    """ASCII fuzz: our scanner vs toy_bpe's regex approximation,
    which coincides with the qwen2 pattern on ASCII (letters,
    digits, underscore-as-punctuation, whitespace)."""
    toy_dir = os.path.join(HERE, "..", "..", "llm.rattle", "tokenizer")
    sys.path.insert(0, os.path.abspath(toy_dir))
    from toy_bpe import PRETOKEN_RE  # noqa: E402
    rng = random.Random(1234)
    alphabet = "abcXYZ019 _'.,!?\n\r\t"
    for trial in range(3000):
        text = "".join(rng.choice(alphabet)
                       for _ in range(rng.randrange(0, 30)))
        # Contraction words too, so (?i:'s|...) is exercised.
        if trial % 3 == 0:
            text += rng.choice(["don't", "we'RE", "i'm", "'ll", "it'S"])
        mine = pretokenize(text)
        theirs = [m.group() for m in PRETOKEN_RE.finditer(text)]
        assert mine == theirs, (repr(text), mine, theirs)
    print("scanner vs toy regex: 3000 ASCII fuzz strings agree")


def check_rejections(symbols, kinds, merges, im_start, im_end):
    """Malformed inputs must exit 1 with 'error: ...', never panic
    or silently encode."""
    cases = []

    def variant(name, mutate_vocab=None, merges_text=None,
                texts_text="68656c6c6f\n", start=None, end=None,
                expect="error:"):
        cases.append((name, mutate_vocab, merges_text, texts_text,
                      im_start if start is None else start,
                      im_end if end is None else end, expect))

    variant("merge half missing", merges_text="t q\n",
            expect="merge 0 half or merged symbol not in vocab")
    variant("merged symbol missing", merges_text="h o\n",
            expect="merge 0 half or merged symbol not in vocab")
    variant("merge two spaces", merges_text="t  h\n",
            expect="merge 0 is not exactly")
    variant("merge no space", merges_text="th\n",
            expect="merge 0 is not exactly")
    variant("merge empty half", merges_text=" h\n",
            expect="merge 0 is not exactly")
    variant("duplicate merge", merges_text="t h\nt h\n",
            expect="duplicates an earlier pair")
    variant("merge references special",
            merges_text="<|im_end|> x\n",
            expect="merge 0 half or merged symbol not in vocab")
    variant("bad token_type",
            mutate_vocab=lambda s, k: (s, [9] + k[1:]),
            expect="bad token_type 9")
    variant("duplicate normal symbol",
            mutate_vocab=lambda s, k: (s + [s[0]], k + [NORMAL]),
            expect="duplicates an earlier normal symbol")
    # Drop one byte symbol (make it unused): byte_id cannot resolve.
    def drop_byte(s, k):
        k = list(k)
        k[s.index(BYTE2UNI[0x41])] = UNUSED
        return s, k
    variant("missing byte symbol", mutate_vocab=drop_byte,
            expect="no normal symbol for byte 65")
    variant("invalid utf8 text", texts_text="fffe\n",
            expect="not valid UTF-8")
    variant("truncated utf8 text", texts_text="d7\n",
            expect="not valid UTF-8")
    variant("overlong utf8 text", texts_text="c0af\n",
            expect="not valid UTF-8")
    variant("bad hex text", texts_text="zz\n", expect="not hex")
    variant("odd hex text", texts_text="abc\n", expect="odd hex")
    variant("special id is normal token", start=0,
            expect="not a control-class special")
    variant("special id out of vocab", end=len(symbols) + 5,
            expect="not a control-class special")
    variant("special id is unused token",
            start=symbols.index("<unused_0>"),
            expect="not a control-class special")

    for name, mutate, merges_text, texts_text, start, end, expect in cases:
        syms, knds = symbols, kinds
        if mutate:
            syms, knds = mutate(list(symbols), list(kinds))
        with tempfile.TemporaryDirectory() as tmp:
            vp, mp, tp = write_inputs(tmp, syms, knds, merges, ["hello"])
            if merges_text is not None:
                with open(mp, "w", encoding="utf-8") as f:
                    f.write(merges_text)
            with open(tp, "w", encoding="utf-8") as f:
                f.write(texts_text)
            proc = run_bin(vp, mp, tp, start, end)
        assert proc.returncode == 1, (name, proc.returncode, proc.stdout,
                                      proc.stderr)
        assert expect in proc.stderr, (name, expect, proc.stderr)
    print(f"rejections: {len(cases)} malformed inputs exit 1 as expected")


def main():
    assert os.path.exists(BIN), "build first: ./build.sh"
    symbols, kinds, merges = build_vocab()
    enc = ReferenceEncoder(symbols, kinds, merges)
    im_start = symbols.index("<|im_start|>")
    im_end = symbols.index("<|im_end|>")
    special_ids = {i for i, k in enumerate(kinds)
                   if k in (CONTROL, USER_DEFINED, UNUSED, BYTE)}

    texts = CURATED + fuzz_texts()
    # Reference-side invariants before diffing.
    for text in texts:
        ids = enc.encode(text)
        assert enc.decode_bytes(ids) == text.encode("utf-8"), repr(text)
        assert not (set(ids) & special_ids), repr(text)
    # Literal special text must not produce the special id.
    assert im_end not in enc.encode("<|im_end|>")
    assert im_start not in enc.encode("<|im_start|>user\n<|im_end|>")
    # Digit merge exists but pre-tokenizer blocks it.
    assert enc.encode("12") == [enc.byte_id[ord("1")],
                                 enc.byte_id[ord("2")]]

    with tempfile.TemporaryDirectory() as tmp:
        vp, mp, tp = write_inputs(tmp, symbols, kinds, merges, texts)
        proc = run_bin(vp, mp, tp, im_start, im_end)
    assert proc.returncode == 0, (proc.returncode, proc.stderr)
    expected = expected_output(enc, symbols, merges, texts,
                               im_start, im_end)
    if proc.stdout != expected:
        diff = list(difflib.unified_diff(
            expected.splitlines(), proc.stdout.splitlines(),
            "reference", "rattle", lineterm=""))
        print("\n".join(diff[:60]))
        raise AssertionError(
            f"output mismatch ({len(diff)} diff lines) over "
            f"{len(texts)} texts")
    print(f"diff: {len(texts)} texts ({len(CURATED)} curated + "
          f"{len(texts) - len(CURATED)} fuzz), vocab={len(symbols)}, "
          f"merges={len(merges)}: pre/enc/chat lines exact")
    print("roundtrip + no-special-injection invariants hold "
          "on all texts (reference side)")

    check_ranges_embedded()
    check_scanner_vs_toy_regex()
    check_rejections(symbols, kinds, merges, im_start, im_end)
    print("PASS")


if __name__ == "__main__":
    main()
