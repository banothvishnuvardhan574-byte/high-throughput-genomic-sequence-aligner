"""Pure-Python Smith-Waterman local sequence alignment baseline."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ScoringConfig:
    """Configurable scoring parameters for Smith-Waterman alignment."""

    match: int = 2
    mismatch: int = -1
    gap: int = -2

    def __post_init__(self) -> None:
        if self.match <= 0:
            raise ValueError("match score must be positive")
        if self.mismatch > 0:
            raise ValueError("mismatch penalty must be <= 0")
        if self.gap >= 0:
            raise ValueError("gap penalty must be negative")


@dataclass(frozen=True)
class AlignmentResult:
    """Result of a local Smith-Waterman alignment."""

    aligned_seq1: str
    aligned_seq2: str
    score: int
    start1: int
    end1: int
    start2: int
    end2: int


def _normalize_sequence(seq: str, name: str) -> str:
    if not isinstance(seq, str):
        raise TypeError(f"{name} must be a str, got {type(seq).__name__}")
    normalized = seq.strip().upper()
    if any(not ch.isalpha() for ch in normalized):
        raise ValueError(f"{name} contains invalid sequence characters")
    return normalized


def build_scoring_matrix(
    seq1: str,
    seq2: str,
    scoring: ScoringConfig | None = None,
) -> list[list[int]]:
    """Build the (len(seq1)+1) x (len(seq2)+1) Smith-Waterman DP matrix."""
    s1 = _normalize_sequence(seq1, "seq1")
    s2 = _normalize_sequence(seq2, "seq2")
    cfg = scoring if scoring is not None else ScoringConfig()

    rows = len(s1) + 1
    cols = len(s2) + 1
    matrix: list[list[int]] = [[0] * cols for _ in range(rows)]

    for i in range(1, rows):
        b1 = s1[i - 1]
        prev_row = matrix[i - 1]
        curr_row = matrix[i]
        for j in range(1, cols):
            sub = cfg.match if b1 == s2[j - 1] else cfg.mismatch
            curr_row[j] = max(
                0,
                prev_row[j - 1] + sub,
                prev_row[j] + cfg.gap,
                curr_row[j - 1] + cfg.gap,
            )

    return matrix


def traceback_alignment(
    seq1: str,
    seq2: str,
    matrix: list[list[int]],
    scoring: ScoringConfig | None = None,
) -> AlignmentResult:
    """Recover the highest-scoring local alignment and 0-based [start, end) coordinates."""
    s1 = _normalize_sequence(seq1, "seq1")
    s2 = _normalize_sequence(seq2, "seq2")
    cfg = scoring if scoring is not None else ScoringConfig()

    if len(matrix) != len(s1) + 1 or any(len(r) != len(s2) + 1 for r in matrix):
        raise ValueError("Scoring matrix dimensions do not match sequences")

    best_score = 0
    best_i = 0
    best_j = 0
    for i, row in enumerate(matrix):
        for j, val in enumerate(row):
            if val > best_score:
                best_score = val
                best_i = i
                best_j = j

    if best_score == 0:
        return AlignmentResult("", "", 0, 0, 0, 0, 0)

    end1, end2 = best_i, best_j
    i, j = best_i, best_j
    aligned1: list[str] = []
    aligned2: list[str] = []

    while i > 0 and j > 0 and matrix[i][j] > 0:
        curr = matrix[i][j]
        sub = cfg.match if s1[i - 1] == s2[j - 1] else cfg.mismatch
        if curr == matrix[i - 1][j - 1] + sub:
            aligned1.append(s1[i - 1])
            aligned2.append(s2[j - 1])
            i -= 1
            j -= 1
        elif curr == matrix[i - 1][j] + cfg.gap:
            aligned1.append(s1[i - 1])
            aligned2.append("-")
            i -= 1
        else:
            aligned1.append("-")
            aligned2.append(s2[j - 1])
            j -= 1

    return AlignmentResult(
        aligned_seq1="".join(reversed(aligned1)),
        aligned_seq2="".join(reversed(aligned2)),
        score=best_score,
        start1=i,
        end1=end1,
        start2=j,
        end2=end2,
    )


def smith_waterman(
    seq1: str,
    seq2: str,
    match: int = 2,
    mismatch: int = -1,
    gap: int = -2,
) -> AlignmentResult:
    """Perform Smith-Waterman local alignment on two sequences."""
    cfg = ScoringConfig(match=match, mismatch=mismatch, gap=gap)
    matrix = build_scoring_matrix(seq1, seq2, cfg)
    return traceback_alignment(seq1, seq2, matrix, cfg)
