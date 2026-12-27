"""Burrows-Wheeler Transform (BWT) and inverse BWT for genomic sequences."""

from __future__ import annotations

DEFAULT_SENTINEL = "$"


def _validate_bwt_input(sequence: str, sentinel: str) -> str:
    if not isinstance(sequence, str):
        raise TypeError(f"sequence must be a str, got {type(sequence).__name__}")
    if not sequence:
        raise ValueError("sequence must not be empty")
    if len(sentinel) != 1:
        raise ValueError("sentinel must be a single character")
    if sentinel in sequence:
        raise ValueError(f"sentinel {sentinel!r} must not appear in sequence")
    return sequence.upper()


def build_suffix_array(text: str) -> list[int]:
    """Build the suffix array of `text` in O(n log n) time using prefix doubling."""
    n = len(text)
    if n == 0:
        return []
    sa = list(range(n))
    rank = [ord(c) for c in text]
    tmp = [0] * n
    k = 1
    while k < n:
        sa.sort(key=lambda i: (rank[i], rank[i + k] if i + k < n else -1))
        tmp[sa[0]] = 0
        for idx in range(1, n):
            prev, curr = sa[idx - 1], sa[idx]
            prev_key = (rank[prev], rank[prev + k] if prev + k < n else -1)
            curr_key = (rank[curr], rank[curr + k] if curr + k < n else -1)
            tmp[curr] = tmp[prev] + (1 if curr_key != prev_key else 0)
        rank, tmp = tmp, rank
        if rank[sa[-1]] == n - 1:
            break
        k <<= 1
    return sa


def burrows_wheeler_transform(
    sequence: str,
    *,
    sentinel: str = DEFAULT_SENTINEL,
) -> tuple[str, list[int]]:
    """Compute the BWT string and suffix array for `sequence + sentinel`."""
    norm = _validate_bwt_input(sequence, sentinel)
    text = norm + sentinel
    sa = build_suffix_array(text)
    n = len(text)
    bwt = "".join(text[(i - 1) % n] for i in sa)
    return bwt, sa


def inverse_bwt(bwt: str, *, sentinel: str = DEFAULT_SENTINEL) -> str:
    """Reconstruct the original sequence (without sentinel) from a BWT string in O(n) time."""
    if not isinstance(bwt, str):
        raise TypeError(f"bwt must be a str, got {type(bwt).__name__}")
    if not bwt:
        raise ValueError("bwt must not be empty")
    if len(sentinel) != 1:
        raise ValueError("sentinel must be a single character")
    if bwt.count(sentinel) != 1:
        raise ValueError(f"bwt must contain exactly one sentinel {sentinel!r}")

    n = len(bwt)
    counts: dict[str, int] = {}
    ranks: list[int] = [0] * n
    for i, ch in enumerate(bwt):
        r = counts.get(ch, 0)
        ranks[i] = r
        counts[ch] = r + 1

    c_table: dict[str, int] = {}
    total = 0
    for ch in sorted(counts):
        c_table[ch] = total
        total += counts[ch]

    idx = 0
    chars: list[str] = []
    for _ in range(n - 1):
        ch = bwt[idx]
        chars.append(ch)
        idx = c_table[ch] + ranks[idx]
    chars.reverse()
    return "".join(chars)
