"""FM-Index implementation using BWT, C-table, and checkpointed Occ table."""

from __future__ import annotations

from genomic_aligner.indexing.bwt import DEFAULT_SENTINEL, burrows_wheeler_transform


class FMIndex:
    """FM-Index supporting O(m) backward search and exact reference location recovery.

    Data structures:
    - `bwt`: Burrows-Wheeler Transform of `reference + sentinel` (length n + 1).
    - `sa`: Suffix array of `reference + sentinel` (length n + 1).
    - `c_table`: Cumulative count of characters strictly smaller than `ch`.
    - `occ_checkpoints`: Checkpointed occurrence counts every `checkpoint_interval`
      positions, giving O(1) amortized `rank(ch, pos)` queries.
    """

    def __init__(
        self,
        reference: str,
        *,
        sentinel: str = DEFAULT_SENTINEL,
        checkpoint_interval: int = 32,
    ) -> None:
        if checkpoint_interval <= 0:
            raise ValueError("checkpoint_interval must be positive")
        self.sentinel = sentinel
        self.checkpoint_interval = checkpoint_interval
        self.reference_length = len(reference)
        self.bwt, self.sa = burrows_wheeler_transform(reference, sentinel=sentinel)
        self.length = len(self.bwt)

        counts: dict[str, int] = {}
        for ch in self.bwt:
            counts[ch] = counts.get(ch, 0) + 1

        self.alphabet = tuple(sorted(counts))
        self.c_table: dict[str, int] = {}
        total = 0
        for ch in self.alphabet:
            self.c_table[ch] = total
            total += counts[ch]

        # Build checkpointed Occ table: occ[ch][k] = count of ch in bwt[:k * interval]
        self._occ: dict[str, list[int]] = {ch: [0] for ch in self.alphabet}
        running: dict[str, int] = {ch: 0 for ch in self.alphabet}
        for i, ch in enumerate(self.bwt, start=1):
            running[ch] += 1
            if i % checkpoint_interval == 0:
                for c in self.alphabet:
                    self._occ[c].append(running[c])

    def rank(self, ch: str, pos: int) -> int:
        """Return number of occurrences of `ch` in `bwt[:pos]`."""
        if ch not in self._occ or pos <= 0:
            return 0
        if pos > self.length:
            pos = self.length
        cp_idx = pos // self.checkpoint_interval
        base = cp_idx * self.checkpoint_interval
        count = self._occ[ch][cp_idx]
        for i in range(base, pos):
            if self.bwt[i] == ch:
                count += 1
        return count

    def backward_search(self, pattern: str) -> tuple[int, int]:
        """Return half-open suffix-array interval [l, r) matching `pattern` in O(m) time."""
        if not pattern:
            return 0, 0
        norm = pattern.upper()
        l, r = 0, self.length
        for ch in reversed(norm):
            if ch not in self.c_table:
                return 0, 0
            c_base = self.c_table[ch]
            l = c_base + self.rank(ch, l)
            r = c_base + self.rank(ch, r)
            if l >= r:
                return 0, 0
        return l, r

    def count(self, pattern: str) -> int:
        """Return the number of exact occurrences of `pattern` in the reference."""
        l, r = self.backward_search(pattern)
        return r - l

    def locate(self, pattern: str) -> list[int]:
        """Return sorted 0-based reference start positions for exact matches of `pattern`."""
        l, r = self.backward_search(pattern)
        if l >= r:
            return []
        return sorted(self.sa[i] for i in range(l, r))
