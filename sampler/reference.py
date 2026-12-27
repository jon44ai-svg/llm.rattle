#!/usr/bin/env python3
"""Reference oracle for llm.rattle stop/EOS handling (s161) and sampling (s162).

Pure stdlib, deterministic. The normative spec and Rattle integration notes
are in sampler/README.md. All comparisons here are float64 on the Python
side; the Rattle diff harness feeds the same inputs and compares selections
(and probabilities within tolerance).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

# GGUF token_type values (llama.cpp ggml_token_type enum)
TOKEN_TYPE_UNDEFINED = 0
TOKEN_TYPE_NORMAL = 1
TOKEN_TYPE_UNKNOWN = 2
TOKEN_TYPE_CONTROL = 3
TOKEN_TYPE_USER_DEFINED = 4
TOKEN_TYPE_UNUSED = 5
TOKEN_TYPE_BYTE = 6
_VALID_TOKEN_TYPES = range(TOKEN_TYPE_NORMAL, TOKEN_TYPE_BYTE + 1)

# Real Qwen3-0.6B Q4_K_M facts (tokenizer/real/results.json, sha256 ac2d9771...)
QWEN3_VOCAB = 151936
QWEN3_EOS_IDS = frozenset({151645, 151643})  # <|im_end|>, <|endoftext|>
QWEN3_PADDING_TOKEN_ID = 151654              # tokenizer.ggml.padding_token_id (<|vision_pad|>)
QWEN3_IM_START = 151644
QWEN3_IM_END = 151645
QWEN3_ENDOFTEXT = 151643
QWEN3_THINK_START = 151667
QWEN3_THINK_END = 151668

_MASK64 = (1 << 64) - 1


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


# --------------------------------------------------------------------- RNG
class SplitMix64:
    """SplitMix64 (Vigna): state += 0x9E3779B97F4A7C15; mix; u = top 53 bits."""

    def __init__(self, seed: int) -> None:
        if not _is_int(seed):
            raise ValueError("seed must be an int")
        self.state = seed & _MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & _MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
        return (z ^ (z >> 31)) & _MASK64

    def next_f64(self) -> float:
        return (self.next_u64() >> 11) * (2.0 ** -53)


# ------------------------------------------------------------- token mask
def build_mask(
    vocab: int,
    token_types: Sequence[int],
    padding_id: Optional[int] = None,
    eos_ids: Sequence[int] = (),
    allow_ids: Sequence[int] = (),
) -> list[bool]:
    """True = masked (cannot be sampled).

    Rules, in order:
      1. CONTROL and UNUSED token types are masked.
      2. padding_id (if given) is masked.
      3. eos_ids and allow_ids override the mask (never masked): EOS tokens
         must stay sampleable so generation can stop normally, and
         user_defined specials (<think>, tool tags) stay allowed via rule 1.
    """
    if not _is_int(vocab) or vocab <= 0:
        raise ValueError("vocab must be a positive int")
    if len(token_types) != vocab:
        raise ValueError(f"len(token_types)={len(token_types)} != vocab={vocab}")
    for i, tt in enumerate(token_types):
        if not _is_int(tt) or tt not in _VALID_TOKEN_TYPES:
            raise ValueError(f"bad token_type {tt!r} at {i}")
    if padding_id is not None and (not _is_int(padding_id) or not 0 <= padding_id < vocab):
        raise ValueError(f"bad padding_id {padding_id!r}")
    allow = set()
    for group in (eos_ids, allow_ids):
        for i in group:
            if not _is_int(i) or not 0 <= i < vocab:
                raise ValueError(f"bad allow id {i!r}")
            allow.add(i)
    mask = [tt in (TOKEN_TYPE_CONTROL, TOKEN_TYPE_UNUSED) for tt in token_types]
    if padding_id is not None:
        mask[padding_id] = True
    for i in allow:
        mask[i] = False
    return mask


def qwen3_token_types() -> list[int]:
    """token_type[] reconstructed from tokenizer/real/results.json counts+specials.

    normal 0..151642, control 151643..151656 and 151659..151664,
    user_defined 151657/151658 and 151665..151668 (tool tags, <think>/</think>),
    unused 151669..151935. Length 151936.
    """
    tt = [TOKEN_TYPE_NORMAL] * 151643
    tt += [TOKEN_TYPE_CONTROL] * (151656 - 151643 + 1)      # 14
    tt += [TOKEN_TYPE_USER_DEFINED] * 2                     # 151657,151658
    tt += [TOKEN_TYPE_CONTROL] * (151664 - 151659 + 1)      # 6
    tt += [TOKEN_TYPE_USER_DEFINED] * 4                     # 151665..151668
    tt += [TOKEN_TYPE_UNUSED] * 267                         # 151669..151935
    assert len(tt) == QWEN3_VOCAB
    return tt


# ------------------------------------------------------------ logit checks
def _check_logits(logits: Sequence[float]) -> int:
    n = len(logits)
    if n == 0:
        raise ValueError("empty logits")
    for i, x in enumerate(logits):
        fx = float(x)
        if math.isnan(fx):
            raise ValueError(f"NaN logit at {i}")
        if fx == math.inf:
            raise ValueError(f"+inf logit at {i}")
        # -inf is allowed: zero probability, excluded from candidates
    return n


def argmax_greedy(logits: Sequence[float], masked: Optional[Sequence[bool]] = None) -> int:
    """Greedy = lowest index of the maximum unmasked logit (engine-v3 semantics)."""
    n = _check_logits(logits)
    if masked is not None and len(masked) != n:
        raise ValueError("len(masked) != len(logits)")
    best = -1
    best_val = -math.inf
    for i, x in enumerate(logits):
        if masked is not None and masked[i]:
            continue
        fx = float(x)
        if best < 0 or fx > best_val:
            best = i
            best_val = fx
    if best < 0 or best_val == -math.inf:
        raise ValueError("no sampleable candidate (all masked or -inf)")
    return best


def rank_candidates(
    scores: Sequence[float], masked: Optional[Sequence[bool]] = None
) -> list[int]:
    """Ids sorted by (-score, id); masked and -inf excluded; lower id wins ties."""
    n = _check_logits(scores)
    if masked is not None and len(masked) != n:
        raise ValueError("len(masked) != len(scores)")
    ids = []
    for i in range(n):
        if masked is not None and masked[i]:
            continue
        if float(scores[i]) == -math.inf:
            continue
        ids.append(i)
    if not ids:
        raise ValueError("no sampleable candidate (all masked or -inf)")
    ids.sort(key=lambda i: (-float(scores[i]), i))
    return ids


def top_k_filter(ranked: Sequence[int], k: Optional[int]) -> list[int]:
    """Keep the first k of ranked; k None or 0 = disabled; k >= n = no-op."""
    if k is None:
        return list(ranked)
    if not _is_int(k) or k < 0:
        raise ValueError("top_k must be an int >= 0 or None")
    if k == 0 or k >= len(ranked):
        return list(ranked)
    return list(ranked[:k])


def top_p_filter(ranked: Sequence[int], scores: Sequence[float], p: Optional[float]) -> list[int]:
    """Nucleus filter over ranked candidates (softmax in float64).

    Sort by (-prob, id); keep the shortest prefix whose sequential cumulative
    probability is >= p (crossing token included, at least one token kept).
    p None or 1.0 = disabled; 0 < p <= 1 required. Returned order is descending
    probability (lower id first on ties).
    """
    if p is None:
        return list(ranked)
    fp = float(p)
    if math.isnan(fp) or math.isinf(fp) or fp <= 0.0 or fp > 1.0:
        raise ValueError("top_p must be in (0, 1]")
    if not ranked:
        raise ValueError("empty candidate list")
    if fp == 1.0:
        return list(ranked)
    vals = [float(scores[i]) for i in ranked]
    m = max(vals)
    if m == -math.inf:
        raise ValueError("no sampleable candidate (all -inf)")
    ws = [math.exp(v - m) for v in vals]
    total = 0.0
    for w in ws:
        total += w
    if total <= 0.0:
        raise ValueError("zero probability mass")
    probs = [w / total for w in ws]
    order = sorted(range(len(ranked)), key=lambda j: (-probs[j], ranked[j]))
    keep = []
    cum = 0.0
    for j in order:
        keep.append(ranked[j])
        cum += probs[j]
        if cum >= fp:
            break
    return keep


def sample_from_scores(
    ids: Sequence[int], scores: Sequence[float], rng: SplitMix64
) -> int:
    """Inverse-CDF draw in ascending token-id order.

    Draws rng.next_f64() exactly once iff len(ids) > 1. target = u * total
    (weights exp(score_i - max)); first id with target < running cumsum wins
    (strict <). Falls back to the last positive-weight id on rounding.
    """
    if not ids:
        raise ValueError("empty candidate list")
    if rng is None:
        raise ValueError("rng required")
    ordered = sorted(ids)
    vals = [float(scores[i]) for i in ordered]
    m = max(vals)
    if m == -math.inf:
        raise ValueError("no sampleable candidate (all -inf)")
    weights = [math.exp(v - m) for v in vals]
    total = 0.0
    for w in weights:
        total += w
    if total <= 0.0:
        raise ValueError("zero probability mass")
    if len(ordered) == 1:
        return ordered[0]
    target = rng.next_f64() * total
    cum = 0.0
    for i, w in zip(ordered, weights):
        cum += w
        if target < cum:
            return i
    for i, w in reversed(list(zip(ordered, weights))):
        if w > 0.0:
            return i
    raise ValueError("no positive-weight candidate")


def sample(
    logits: Sequence[float],
    temperature: float = 0.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    rng: Optional[SplitMix64] = None,
    masked: Optional[Sequence[bool]] = None,
) -> int:
    """Sampler pipeline: mask -> temperature -> top_k -> softmax -> top_p -> draw.

    temperature == 0 -> greedy argmax (lowest-id tie), no rng needed/consumed.
    temperature > 0 requires rng and consumes it iff >1 candidate survives.
    """
    n = _check_logits(logits)
    if masked is not None and len(masked) != n:
        raise ValueError("len(masked) != len(logits)")
    if temperature is None:
        temperature = 0.0
    if not isinstance(temperature, (int, float)) or isinstance(temperature, bool):
        raise ValueError("bad temperature")
    temp = float(temperature)
    if math.isnan(temp) or math.isinf(temp) or temp < 0.0:
        raise ValueError("temperature must be finite and >= 0")
    if top_k is not None and (not _is_int(top_k) or top_k < 0):
        raise ValueError("top_k must be an int >= 0 or None")
    if top_p is not None:
        fp = float(top_p)
        if math.isnan(fp) or math.isinf(fp) or fp <= 0.0 or fp > 1.0:
            raise ValueError("top_p must be in (0, 1]")
    if temp == 0.0:
        return argmax_greedy(logits, masked)
    if rng is None:
        raise ValueError("rng required when temperature > 0")
    scores = []
    for i, x in enumerate(logits):
        if masked is not None and masked[i]:
            scores.append(-math.inf)
        else:
            fx = float(x)
            if fx == -math.inf:
                scores.append(-math.inf)
            else:
                s = fx / temp
                if math.isinf(s):
                    raise ValueError(f"scaled logit overflow at {i} (temperature too small)")
                scores.append(s)
    ranked = rank_candidates(scores, masked)
    ranked = top_k_filter(ranked, top_k)
    ranked = top_p_filter(ranked, scores, top_p)
    return sample_from_scores(ranked, scores, rng)


# ---------------------------------------------------------------- stop/EOS
@dataclass(frozen=True)
class StopMatch:
    kind: str            # "eos" or "stop"
    seq: tuple           # matched token ids
    matched_len: int     # len(seq)
    keep_len: int        # generated ids to keep for visible output


def _validate_stop_sequences(stop_sequences: Sequence[Sequence[int]]) -> list[tuple]:
    out = []
    for seq in stop_sequences:
        if isinstance(seq, (str, bytes)):
            raise ValueError("stop sequence must be a sequence of token ids")
        s = tuple(seq)
        if len(s) == 0:
            raise ValueError("empty stop sequence")
        for t in s:
            if not _is_int(t) or t < 0:
                raise ValueError(f"bad stop token id {t!r}")
        out.append(s)
    return out


def _validate_eos(eos_ids: Sequence[int]) -> frozenset:
    out = set()
    for t in eos_ids:
        if not _is_int(t) or t < 0:
            raise ValueError(f"bad eos token id {t!r}")
        out.add(t)
    return frozenset(out)


def _check_stop(ids: Sequence[int], eos_set: frozenset, seqs: Sequence[tuple]):
    if not ids:
        return None
    last = ids[-1]
    if last in eos_set:
        # EOS is kept in generated ids (engine-v3 semantics), decodes to empty.
        return StopMatch("eos", (last,), 1, len(ids))
    best = None
    for s in seqs:
        n = len(s)
        if n <= len(ids) and tuple(ids[-n:]) == s:
            if best is None or n > best.matched_len:
                best = StopMatch("stop", s, n, len(ids) - n)
    return best


def check_stop(
    ids: Sequence[int],
    eos_ids: Sequence[int] = (),
    stop_sequences: Sequence[Sequence[int]] = (),
) -> Optional[StopMatch]:
    """Check a generated-token list for a stop condition.

    Order: EOS wins if the last token is in eos_ids. Otherwise the longest
    stop sequence matching a suffix wins (first listed on equal length).
    For a stop-sequence match keep_len trims the matched tokens from the
    visible output; for EOS keep_len == len(ids) (EOS stays in ids).
    """
    for t in ids:
        if not _is_int(t) or t < 0:
            raise ValueError(f"bad generated token id {t!r}")
    eos_set = _validate_eos(eos_ids)
    seqs = _validate_stop_sequences(stop_sequences)
    return _check_stop(ids, eos_set, seqs)


class StopMatcher:
    """Online suffix checker: feed one generated token at a time."""

    def __init__(
        self,
        eos_ids: Sequence[int] = (),
        stop_sequences: Sequence[Sequence[int]] = (),
    ) -> None:
        self.eos_ids = _validate_eos(eos_ids)
        self.stop_sequences = tuple(_validate_stop_sequences(stop_sequences))
        self.ids: list[int] = []
        self.stop: Optional[StopMatch] = None

    def feed(self, token: int) -> Optional[StopMatch]:
        if self.stop is not None:
            raise ValueError("matcher already stopped")
        if not _is_int(token) or token < 0:
            raise ValueError(f"bad generated token id {token!r}")
        self.ids.append(token)
        self.stop = _check_stop(self.ids, self.eos_ids, self.stop_sequences)
        return self.stop


@dataclass(frozen=True)
class Generation:
    ids: tuple
    stop: Optional[StopMatch]
    reason: str  # "eos", "stop", or "max_new"


def generate(
    sample_next: Callable[[tuple], int],
    max_new: int,
    eos_ids: Sequence[int] = (),
    stop_sequences: Sequence[Sequence[int]] = (),
) -> Generation:
    """Reference generation loop: append sampled ids, check stop first, then cap.

    sample_next(ids_so_far) -> next token id. Check order per step:
    append token -> check_stop (EOS/longest stop suffix) -> max_new cap.
    """
    if not _is_int(max_new) or max_new < 0:
        raise ValueError("max_new must be an int >= 0")
    matcher = StopMatcher(eos_ids, stop_sequences)
    for _ in range(max_new):
        tok = sample_next(tuple(matcher.ids))
        m = matcher.feed(tok)
        if m is not None:
            return Generation(tuple(matcher.ids), m, m.kind)
    return Generation(tuple(matcher.ids), None, "max_new")


# ----------------------------------------------------------- golden vectors
def golden_lines() -> list[str]:
    """Deterministic vectors for a Rattle sampler diff harness (see README)."""
    lines = []
    rng = SplitMix64(0)
    lines.append(f"rng splitmix64 seed=0 u64={rng.next_u64():016x}")
    lines.append(f"rng splitmix64 seed=0 u64={rng.next_u64():016x}")
    logits = [0.5, 2.0, 2.0, 1.0]
    lines.append(f"greedy logits={logits} -> {argmax_greedy(logits)}")
    mask = [False, True, False, False]
    lines.append(f"greedy masked logits={logits} mask={mask} -> {argmax_greedy(logits, mask)}")
    for seed, k, p, temp in ((1, None, None, 1.0), (2, 2, None, 1.0), (3, None, 0.5, 1.0), (4, None, None, 0.5)):
        lg = [0.0, 0.0, 0.0, 0.0]
        tok = sample(lg, temperature=temp, top_k=k, top_p=p, rng=SplitMix64(seed))
        lines.append(
            f"sample logits={lg} temp={temp} k={k} p={p} seed={seed} -> {tok}"
        )
    lines.append(
        f"stop eos ids=[1,151645] -> {check_stop([1, 151645], QWEN3_EOS_IDS)}"
    )
    lines.append(
        f"stop seq ids=[1,7,8] seqs=[[7,8],[8]] -> "
        f"{check_stop([1, 7, 8], QWEN3_EOS_IDS, [[7, 8], [8]])}"
    )
    return lines


if __name__ == "__main__":
    for line in golden_lines():
        print(line)
