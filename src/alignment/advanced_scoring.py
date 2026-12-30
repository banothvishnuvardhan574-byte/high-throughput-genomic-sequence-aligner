"""IUPAC ambiguity-aware and FASTQ quality-aware Smith-Waterman alignment."""

from __future__ import annotations

from src.alignment.results import AlignmentResult
from src.alignment.scoring import ScoringConfig
from src.ingestion.validator import validate_dna_sequence

IUPAC_BASES: dict[str, frozenset[str]] = {
    "A": frozenset({"A"}),
    "C": frozenset({"C"}),
    "G": frozenset({"G"}),
    "T": frozenset({"T"}),
    "R": frozenset({"A", "G"}),
    "Y": frozenset({"C", "T"}),
    "S": frozenset({"G", "C"}),
    "W": frozenset({"A", "T"}),
    "K": frozenset({"G", "T"}),
    "M": frozenset({"A", "C"}),
    "B": frozenset({"C", "G", "T"}),
    "D": frozenset({"A", "G", "T"}),
    "H": frozenset({"A", "C", "T"}),
    "V": frozenset({"A", "C", "G"}),
    "N": frozenset({"A", "C", "G", "T"}),
}


def phred_char_to_score(char: str) -> int:
    """Convert a single Phred+33 ASCII character into its integer quality score."""
    if len(char) != 1:
        raise ValueError("Expected a single ASCII quality character")
    code = ord(char)
    if code < 33 or code > 126:
        raise ValueError(f"Invalid Phred+33 ASCII character: {char!r}")
    return code - 33


def quality_weight(quality_char: str | None, max_q: float = 40.0) -> float:
    """Map a Phred+33 character to a confidence weight in [0.0, 1.0]."""
    if quality_char is None:
        return 1.0
    q = phred_char_to_score(quality_char)
    return min(1.0, q / max_q)


def score_base_pair(
    base_1: str,
    base_2: str,
    scoring: ScoringConfig,
    use_iupac: bool = True,
    quality_1: str | None = None,
    quality_2: str | None = None,
) -> float:
    """Score a pair of DNA bases with optional IUPAC and Phred+33 quality support."""
    if base_1 == base_2 and (base_1 != "N" or not use_iupac):
        raw = float(scoring.match)
    elif use_iupac:
        set_1 = IUPAC_BASES[base_1]
        set_2 = IUPAC_BASES[base_2]
        if set_1 & set_2:
            overlap = len(set_1 & set_2) / max(len(set_1), len(set_2))
            raw = scoring.match * overlap
        else:
            raw = float(scoring.mismatch)
    else:
        raw = float(scoring.mismatch)

    confidence = min(quality_weight(quality_1), quality_weight(quality_2))
    return raw * confidence


def smith_waterman_advanced(
    sequence_1: str,
    sequence_2: str,
    quality_1: str | None = None,
    quality_2: str | None = None,
    scoring: ScoringConfig | None = None,
    use_iupac: bool = True,
) -> AlignmentResult:
    """Run local Smith-Waterman alignment with IUPAC and FASTQ quality awareness."""
    seq_1 = validate_dna_sequence(sequence_1, allow_iupac=True, allow_empty=True)
    seq_2 = validate_dna_sequence(sequence_2, allow_iupac=True, allow_empty=True)
    config = scoring if scoring is not None else ScoringConfig()

    if quality_1 is not None and len(quality_1) != len(seq_1):
        raise ValueError("quality_1 length must match sequence_1 length")
    if quality_2 is not None and len(quality_2) != len(seq_2):
        raise ValueError("quality_2 length must match sequence_2 length")

    if not seq_1 or not seq_2:
        return AlignmentResult(0, "", "")

    rows = len(seq_1)
    cols = len(seq_2)
    matrix: list[list[float]] = [[0.0] * (cols + 1) for _ in range(rows + 1)]
    trace: list[list[int]] = [[0] * (cols + 1) for _ in range(rows + 1)]

    best_score = 0.0
    best_r = 0
    best_c = 0

    for i in range(1, rows + 1):
        b1 = seq_1[i - 1]
        q1 = quality_1[i - 1] if quality_1 is not None else None
        for j in range(1, cols + 1):
            b2 = seq_2[j - 1]
            q2 = quality_2[j - 1] if quality_2 is not None else None
            sub = score_base_pair(b1, b2, config, use_iupac=use_iupac, quality_1=q1, quality_2=q2)
            diag = matrix[i - 1][j - 1] + sub
            up = matrix[i - 1][j] + config.gap
            left = matrix[i][j - 1] + config.gap

            val = 0.0
            direction = 0
            if diag > val:
                val = diag
                direction = 1
            if up > val:
                val = up
                direction = 2
            if left > val:
                val = left
                direction = 3

            matrix[i][j] = val
            trace[i][j] = direction
            if val > best_score:
                best_score = val
                best_r = i
                best_c = j

    if best_score == 0.0:
        return AlignmentResult(0, "", "")

    aligned_1: list[str] = []
    aligned_2: list[str] = []
    r, c = best_r, best_c
    while r > 0 and c > 0 and matrix[r][c] > 0.0:
        d = trace[r][c]
        if d == 1:
            aligned_1.append(seq_1[r - 1])
            aligned_2.append(seq_2[c - 1])
            r -= 1
            c -= 1
        elif d == 2:
            aligned_1.append(seq_1[r - 1])
            aligned_2.append("-")
            r -= 1
        elif d == 3:
            aligned_1.append("-")
            aligned_2.append(seq_2[c - 1])
            c -= 1
        else:
            break

    return AlignmentResult(
        score=int(round(best_score)),
        aligned_sequence_1="".join(reversed(aligned_1)),
        aligned_sequence_2="".join(reversed(aligned_2)),
    )
