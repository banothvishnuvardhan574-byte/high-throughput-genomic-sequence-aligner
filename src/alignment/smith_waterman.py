"""Smith-Waterman local DNA sequence alignment."""

from src.alignment.scoring import ScoringConfig
from src.ingestion.validator import validate_dna_sequence


def build_scoring_matrix(
    sequence_1: str,
    sequence_2: str,
    scoring: ScoringConfig | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Build the Smith-Waterman dynamic-programming score matrix."""
    normalized_1 = validate_dna_sequence(
        sequence_1, allow_iupac=True, allow_empty=True
    )
    normalized_2 = validate_dna_sequence(
        sequence_2, allow_iupac=True, allow_empty=True
    )
    config = scoring if scoring is not None else ScoringConfig()
    matrix = [[0] * (len(normalized_2) + 1) for _ in range(len(normalized_1) + 1)]

    for row, base_1 in enumerate(normalized_1, start=1):
        for column, base_2 in enumerate(normalized_2, start=1):
            substitution = config.match if base_1 == base_2 else config.mismatch
            matrix[row][column] = max(
                0,
                matrix[row - 1][column - 1] + substitution,
                matrix[row - 1][column] + config.gap,
                matrix[row][column - 1] + config.gap,
            )

    return tuple(tuple(row) for row in matrix)
