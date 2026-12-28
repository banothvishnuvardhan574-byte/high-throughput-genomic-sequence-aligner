"""Seed-based candidate filtering using FM-Index before Smith-Waterman alignment."""

from __future__ import annotations

from dataclasses import dataclass

from genomic_aligner.indexing.fm_index import FMIndex


@dataclass(frozen=True)
class CandidateInterval:
    """A 0-based half-open reference interval [start, end) nominated by seed hits."""

    start: int
    end: int
    hit_count: int


@dataclass(frozen=True)
class CandidateFilterConfig:
    """Configuration for seed-and-extend candidate filtering.

    Note on sensitivity: seed-based filtering is a heuristic. Queries shorter than
    `seed_length` or alignments without any exact `seed_length` match (e.g. high
    divergence with mismatches every < `seed_length` bases) will produce no
    candidates unless `seed_length` is reduced.
    """

    seed_length: int = 12
    step: int = 4
    padding: int = 32
    max_candidates: int = 16
    skip_ambiguous_seeds: bool = True

    def __post_init__(self) -> None:
        if self.seed_length <= 0:
            raise ValueError("seed_length must be positive")
        if self.step <= 0:
            raise ValueError("step must be positive")
        if self.padding < 0:
            raise ValueError("padding must be non-negative")
        if self.max_candidates <= 0:
            raise ValueError("max_candidates must be positive")


class CandidateFilter:
    """Identify promising reference intervals for a query using an FMIndex."""

    def __init__(
        self,
        index: FMIndex,
        config: CandidateFilterConfig | None = None,
    ) -> None:
        self.index = index
        self.config = config if config is not None else CandidateFilterConfig()

    def find_candidates(self, query: str) -> list[CandidateInterval]:
        """Return merged, ranked candidate reference intervals for `query`."""
        q = query.upper()
        q_len = len(q)
        ref_len = self.index.reference_length
        k = self.config.seed_length
        if q_len == 0 or ref_len == 0:
            return []
        if q_len < k or ref_len < k:
            return [CandidateInterval(0, ref_len, 0)]

        raw_intervals: list[tuple[int, int]] = []
        pad = self.config.padding

        offsets = list(range(0, q_len - k + 1, self.config.step))
        if offsets[-1] != q_len - k:
            offsets.append(q_len - k)

        for q_offset in offsets:
            seed = q[q_offset : q_offset + k]
            if self.config.skip_ambiguous_seeds and "N" in seed:
                continue
            for ref_pos in self.index.locate(seed):
                est_start = ref_pos - q_offset - pad
                est_end = ref_pos - q_offset + q_len + pad
                start = max(0, est_start)
                end = min(ref_len, est_end)
                if start < end:
                    raw_intervals.append((start, end))

        if not raw_intervals:
            return []

        raw_intervals.sort()
        merged: list[CandidateInterval] = []
        cur_start, cur_end = raw_intervals[0]
        cur_hits = 1

        for s, e in raw_intervals[1:]:
            if s <= cur_end:
                cur_end = max(cur_end, e)
                cur_hits += 1
            else:
                merged.append(CandidateInterval(cur_start, cur_end, cur_hits))
                cur_start, cur_end, cur_hits = s, e, 1
        merged.append(CandidateInterval(cur_start, cur_end, cur_hits))

        merged.sort(key=lambda c: (-c.hit_count, c.start))
        return merged[: self.config.max_candidates]
