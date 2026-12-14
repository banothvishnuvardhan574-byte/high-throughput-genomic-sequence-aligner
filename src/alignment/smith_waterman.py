"""Smith-Waterman local DNA sequence alignment."""

from src.alignment.scoring import ScoringConfig
from src.alignment.results import AlignmentResult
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
    row_width = len(normalized_2) + 1
    previous_row = (0,) * row_width
    matrix_rows = [previous_row]

    for base_1 in normalized_1:
        current_row = [0] * row_width
        for column, base_2 in enumerate(normalized_2, start=1):
            substitution = config.match if base_1 == base_2 else config.mismatch
            current_row[column] = max(
                0,
                previous_row[column - 1] + substitution,
                previous_row[column] + config.gap,
                current_row[column - 1] + config.gap,
            )
        previous_row = tuple(current_row)
        matrix_rows.append(previous_row)

    return tuple(matrix_rows)


def traceback_alignment(
    sequence_1: str,
    sequence_2: str,
    matrix: tuple[tuple[int, ...], ...],
    scoring: ScoringConfig | None = None,
) -> tuple[str, str, int]:
    """Recover the highest-scoring local alignment from a score matrix."""
    normalized_1 = validate_dna_sequence(
        sequence_1, allow_iupac=True, allow_empty=True
    )
    normalized_2 = validate_dna_sequence(
        sequence_2, allow_iupac=True, allow_empty=True
    )
    if len(matrix) != len(normalized_1) + 1 or any(
        len(row) != len(normalized_2) + 1 for row in matrix
    ):
        raise ValueError("Scoring matrix dimensions do not match the sequences")

    best_score = 0
    row_index = 0
    column_index = 0
    for row, values in enumerate(matrix):
        for column, score in enumerate(values):
            if score > best_score:
                best_score = score
                row_index = row
                column_index = column

    if best_score == 0:
        return "", "", 0

    config = scoring if scoring is not None else ScoringConfig()
    aligned_1: list[str] = []
    aligned_2: list[str] = []
    while row_index > 0 and column_index > 0 and matrix[row_index][column_index] > 0:
        current_score = matrix[row_index][column_index]
        substitution = (
            config.match
            if normalized_1[row_index - 1] == normalized_2[column_index - 1]
            else config.mismatch
        )
        if current_score == matrix[row_index - 1][column_index - 1] + substitution:
            aligned_1.append(normalized_1[row_index - 1])
            aligned_2.append(normalized_2[column_index - 1])
            row_index -= 1
            column_index -= 1
        elif current_score == matrix[row_index - 1][column_index] + config.gap:
            aligned_1.append(normalized_1[row_index - 1])
            aligned_2.append("-")
            row_index -= 1
        elif current_score == matrix[row_index][column_index - 1] + config.gap:
            aligned_1.append("-")
            aligned_2.append(normalized_2[column_index - 1])
            column_index -= 1
        else:
            raise ValueError("Scoring matrix is inconsistent with the scoring config")

    return "".join(reversed(aligned_1)), "".join(reversed(aligned_2)), best_score


def smith_waterman(
    sequence_1: str,
    sequence_2: str,
    scoring: ScoringConfig | None = None,
) -> AlignmentResult:
    """Return the best local alignment between two DNA sequences."""
    config = scoring if scoring is not None else ScoringConfig()
    matrix = build_scoring_matrix(sequence_1, sequence_2, config)
    aligned_1, aligned_2, score = traceback_alignment(
        sequence_1, sequence_2, matrix, config
    )
    return AlignmentResult(score, aligned_1, aligned_2)
