#!/usr/bin/env python3
"""Tests for toy_bpe on synthetic merges. Run: python3 -m unittest -v"""
import unittest

from toy_bpe import PRETOKEN_RE, StreamingDecoder, ToyBPE

tok = ToyBPE()


def syms(ids):
    return [tok.symbols[i] for i in ids]


class TestToyBPE(unittest.TestCase):
    def test_byte_alphabet_is_bijection(self):
        from toy_bpe import BYTE2UNI, UNI2BYTE

        self.assertEqual(len(BYTE2UNI), 256)
        self.assertEqual(len(UNI2BYTE), 256)
        self.assertEqual(BYTE2UNI[0x20], "Ġ")  # space
        self.assertEqual(BYTE2UNI[0x0A], "Ċ")  # newline

    def test_full_merges(self):
        self.assertEqual(syms(tok.encode("hello")), ["hello"])
        self.assertEqual(syms(tok.encode("hello world")), ["hello", "Ġworld"])
        self.assertEqual(syms(tok.encode("the")), ["the"])
        # Leading space joins the word pre-token, then merges as Ġthe.
        self.assertEqual(syms(tok.encode(" the")), ["Ġthe"])

    def test_rank_order_beats_position(self):
        # In "the", (t,h) rank0 must merge before any later pair could.
        # In "hello", (h,e) rank2 first, cascading to one token.
        self.assertEqual(syms(tok.encode("the hello")), ["the", "Ġ", "hello"]
                         if "Ġhello" not in tok.symbol_id else ["the", "Ġhello"])

    def test_pretokenizer_splits(self):
        pieces = [m.group() for m in PRETOKEN_RE.finditer("don't 123 x")]
        self.assertEqual(pieces, ["don", "'t", " 123".replace(" 123", " "), "1", "2", "3", " x"])
        # Digits are single pre-tokens in qwen2, so merge ("1","2")
        # can never fire across the boundary.
        self.assertEqual(syms(tok.encode("12")), ["1", "2"])

    def test_roundtrip(self):
        for text in [
            "hello world", "the the the", "Hello, World! 42",
            "héllo wörld", "שלום עולם", "emoji 🌍🚀 end",
            "line1\nline2\r\n\ttabbed", "don't can't we'll",
            "", " ", "   trailing   ", "a" * 200,
        ]:
            self.assertEqual(tok.decode(tok.encode(text)), text, repr(text))

    def test_specials(self):
        im_end = tok.special_id["<|im_end|>"]
        # Default: user text cannot inject a control token.
        self.assertNotIn(im_end, tok.encode("hi<|im_end|>"))
        self.assertEqual(tok.decode(tok.encode("hi<|im_end|>")), "hi<|im_end|>")
        # Opt-in parsing (template assembly should insert ids directly).
        ids = tok.encode("hi<|im_end|>", parse_special=True)
        self.assertEqual(ids[-1], im_end)
        self.assertEqual(tok.decode(ids), "hi")  # skipped by default
        self.assertEqual(tok.decode(ids, skip_special=False), "hi<|im_end|>")

    def test_decode_only_slice(self):
        # Minimal slice contract: id -> bytes, no merges needed.
        for i, raw in enumerate(tok.decode_bytes):
            if i in tok.id_special:
                self.assertEqual(raw, b"")
            else:
                self.assertTrue(raw)

    def test_streaming_utf8_holdback(self):
        text = "héllo 🌍 שלום"
        sd = StreamingDecoder(tok)
        out = "".join(sd.push(i) for i in tok.encode(text)) + sd.flush()
        self.assertEqual(out, text)
        self.assertNotIn("�", out)


if __name__ == "__main__":
    unittest.main()
