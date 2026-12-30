#!/usr/bin/env python3
"""Split-GGUF mmap tensor resolver (s725, Qwen4 wave 1).

Resolves a GGUF shard set (real Qwen4: 3 shards, 882 tensors) into
one merged tensor directory; tensor/row byte ranges are read through
per-shard mmap, never by loading whole files. Header parsing reuses
loader/gguf/gguf_ref.py in header-prefix mode. Stdlib only.

Named errors (SplitError, prefix before ':'):
  missing-shard, split-mismatch, incomplete-split, duplicate-tensor,
  truncated, unknown-tensor, range, bad-header
"""
from __future__ import annotations

import mmap
import os
import re
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "loader", "gguf"))
from gguf_ref import GGML_TYPES, GgufError, parse  # noqa: E402

HEADER_CAP = 512 << 20  # shard1 tokenizer metadata is MBs, not GBs


class SplitError(ValueError):
    pass


@dataclass(frozen=True)
class TensorRef:
    name: str
    dims: tuple[int, ...]   # ggml ne[], innermost first
    type_id: int
    shard: int              # 0-based split.no
    offset: int             # absolute byte offset within that shard file
    byte_size: int

    @property
    def type_name(self) -> str:
        return GGML_TYPES[self.type_id][0]

    @property
    def row_bytes(self) -> int:
        rows = 1
        for d in self.dims[1:]:
            rows *= d
        return self.byte_size // rows

    @property
    def n_rows(self) -> int:
        return self.byte_size // self.row_bytes


def _parse_header(path: str):
    """Parse only the header prefix of one shard (growing reads)."""
    size = os.path.getsize(path)
    if size == 0:
        raise SplitError(f"truncated: {path} is empty")
    want = min(size, 1 << 20)
    while True:
        with open(path, "rb") as f:
            data = f.read(want)
        try:
            return parse(data, file_size=size), size
        except GgufError as e:
            msg = str(e)
            growable = ("truncated" in msg or "exceeds remaining" in msg
                        or "beyond end of file" in msg)
            if growable and want < min(size, HEADER_CAP):
                want = min(size, HEADER_CAP, want * 4)
                continue
            if growable and want < size:
                raise SplitError(
                    f"truncated: header of {path} exceeds "
                    f"{HEADER_CAP} B cap or file is corrupt: {msg}")
            raise SplitError(f"bad-header: {path}: {msg}")


class SplitGguf:
    """Merged directory over a GGUF shard set. Use as context manager."""

    def __init__(self, paths: list[str]):
        if not paths:
            raise SplitError("missing-shard: no shard paths given")
        self.paths = list(paths)
        self._files, self._mmaps = [], []
        try:
            self._open()
        except Exception:
            self.close()
            raise

    def _open(self):
        shards = []  # (split_no, path, GgufFile, file_size)
        for path in self.paths:
            if not os.path.isfile(path):
                raise SplitError(f"missing-shard: {path} not found")
            g, size = _parse_header(path)
            shards.append((g.metadata.get("split.no", 0), path, g, size))
        counts = {g.metadata.get("split.count", 1) for _, _, g, _ in shards}
        totals = {g.metadata.get("split.tensors.count", 0)
                  for _, _, g, _ in shards}
        archs = {g.metadata.get("general.architecture")
                 for _, _, g, _ in shards}
        if len(counts) != 1 or len(totals) != 1:
            raise SplitError(
                f"split-mismatch: shards disagree on split.count/"
                f"split.tensors.count: {counts} / {totals}")
        if len(archs) != 1:
            raise SplitError(
                f"split-mismatch: shards disagree on architecture: {archs}")
        self.split_count = counts.pop()
        self.split_tensors = totals.pop()
        self.architecture = archs.pop()
        nos = sorted(no for no, _, _, _ in shards)
        if nos != list(range(self.split_count)):
            if len(set(nos)) != len(nos):
                raise SplitError(
                    f"split-mismatch: duplicate split.no in {nos} "
                    f"(split.count={self.split_count})")
            raise SplitError(
                f"incomplete-split: have split.no {nos} of "
                f"{self.split_count} shards; missing "
                f"{sorted(set(range(self.split_count)) - set(nos))}")
        shards.sort(key=lambda s: s[0])
        self.metadata = dict(shards[0][2].metadata)
        self.tensors: dict[str, TensorRef] = {}
        self._shard_paths = []
        for no, path, g, _size in shards:
            self._shard_paths.append(path)
            for t in g.tensors:
                if t.name in self.tensors:
                    raise SplitError(
                        f"duplicate-tensor: {t.name!r} in shard {no} "
                        f"and shard {self.tensors[t.name].shard}")
                self.tensors[t.name] = TensorRef(
                    t.name, t.dims, t.type_id, no, t.abs_offset,
                    t.byte_size)
        if self.split_tensors and len(self.tensors) != self.split_tensors:
            raise SplitError(
                f"incomplete-split: {len(self.tensors)} of "
                f"{self.split_tensors} tensors present across "
                f"{self.split_count} shard(s)")
        for path in self._shard_paths:
            f = open(path, "rb")
            self._files.append(f)
            self._mmaps.append(mmap.mmap(f.fileno(), 0,
                                         access=mmap.ACCESS_READ))

    @classmethod
    def open_first(cls, first_path: str) -> "SplitGguf":
        """Open from shard 1 path, deriving -00002-of-00003 siblings."""
        g, _ = _parse_header(first_path) \
            if os.path.isfile(first_path) else (None, None)
        if g is None:
            raise SplitError(f"missing-shard: {first_path} not found")
        count = g.metadata.get("split.count", 1)
        if count == 1:
            return cls([first_path])
        m = re.search(r"-(\d{5})-of-(\d{5})(\.gguf)$", first_path)
        if not m:
            raise SplitError(
                f"split-mismatch: split.count={count} but {first_path} "
                f"has no -NNNNN-of-NNNNN.gguf suffix to derive siblings")
        paths = [re.sub(r"-\d{5}-of-\d{5}\.gguf$",
                        f"-{i + 1:05d}-of-{count:05d}.gguf", first_path)
                 for i in range(count)]
        return cls(paths)

    def __len__(self):
        return len(self.tensors)

    def ref(self, name: str) -> TensorRef:
        try:
            return self.tensors[name]
        except KeyError:
            raise SplitError(f"unknown-tensor: {name!r}") from None

    def read(self, name: str, offset: int = 0,
             length: int | None = None) -> bytes:
        r = self.ref(name)
        if length is None:
            length = r.byte_size - offset
        if offset < 0 or length < 0 or offset + length > r.byte_size:
            raise SplitError(
                f"range: {name!r} read [{offset},{offset + length}) "
                f"outside byte_size {r.byte_size}")
        mm = self._mmaps[r.shard]
        return mm[r.offset + offset: r.offset + offset + length]

    def read_rows(self, name: str, start_row: int, n_rows: int) -> bytes:
        r = self.ref(name)
        if start_row < 0 or n_rows < 0 or start_row + n_rows > r.n_rows:
            raise SplitError(
                f"range: {name!r} rows [{start_row},"
                f"{start_row + n_rows}) outside n_rows {r.n_rows}")
        return self.read(name, start_row * r.row_bytes,
                         n_rows * r.row_bytes)

    def close(self):
        for mm in self._mmaps:
            mm.close()
        for f in self._files:
            f.close()
        self._mmaps, self._files = [], []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
