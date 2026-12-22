"""CUDA score calculation for Smith-Waterman local DNA alignment."""

import numpy as np
from numba import cuda

from src.alignment.scoring import ScoringConfig
from src.ingestion.validator import validate_dna_sequence


_THREADS_PER_BLOCK = 128


@cuda.jit
def _initialize_boundaries(score_matrix, row_count, column_count):
    offset = cuda.grid(1)
    if offset < row_count:
        score_matrix[offset * column_count] = 0
    if offset > 0 and offset < column_count:
        score_matrix[offset] = 0


@cuda.jit
def _fill_diagonal(
    sequence_1,
    sequence_2,
    score_matrix,
    maximum_score,
    column_count,
    diagonal,
    first_row,
    diagonal_cell_count,
    match_score,
    mismatch_score,
    gap_score,
):
    """Compute independent Smith-Waterman cells from one anti-diagonal."""
    offset = cuda.grid(1)
    if offset >= diagonal_cell_count:
        return

    row = first_row + offset
    column = diagonal - row
    matrix_index = row * column_count + column
    previous_diagonal = (row - 1) * column_count + column - 1
    previous_row = (row - 1) * column_count + column
    previous_column = row * column_count + column - 1

    substitution = mismatch_score
    if sequence_1[row - 1] == sequence_2[column - 1]:
        substitution = match_score

    score = score_matrix[previous_diagonal] + substitution
    candidate = score_matrix[previous_row] + gap_score
    if candidate > score:
        score = candidate
    candidate = score_matrix[previous_column] + gap_score
    if candidate > score:
        score = candidate
    if score < 0:
        score = 0

    score_matrix[matrix_index] = score
    cuda.atomic.max(maximum_score, 0, score)


def smith_waterman_gpu_score(
    sequence_1: str,
    sequence_2: str,
    scoring: ScoringConfig | None = None,
) -> int:
    """Return a Smith-Waterman score computed by a CUDA anti-diagonal kernel."""
    normalized_1 = validate_dna_sequence(
        sequence_1, allow_iupac=True, allow_empty=True
    )
    normalized_2 = validate_dna_sequence(
        sequence_2, allow_iupac=True, allow_empty=True
    )
    if not normalized_1 or not normalized_2:
        return 0
    if not cuda.is_available():
        raise RuntimeError(
            "Numba CUDA is unavailable; install a compatible CUDA toolkit "
            "and verify the NVIDIA driver and GPU setup."
        )

    config = scoring if scoring is not None else ScoringConfig()
    row_count = len(normalized_1) + 1
    column_count = len(normalized_2) + 1
    device_sequence_1 = cuda.to_device(
        np.frombuffer(normalized_1.encode("ascii"), dtype=np.uint8)
    )
    device_sequence_2 = cuda.to_device(
        np.frombuffer(normalized_2.encode("ascii"), dtype=np.uint8)
    )
    device_matrix = cuda.device_array(row_count * column_count, dtype=np.int32)
    device_maximum_score = cuda.to_device(np.zeros(1, dtype=np.int32))

    boundary_count = max(row_count, column_count)
    boundary_blocks = (
        boundary_count + _THREADS_PER_BLOCK - 1
    ) // _THREADS_PER_BLOCK
    _initialize_boundaries[boundary_blocks, _THREADS_PER_BLOCK](
        device_matrix, row_count, column_count
    )

    for diagonal in range(2, row_count + column_count - 1):
        first_row = max(1, diagonal - len(normalized_2))
        last_row = min(len(normalized_1), diagonal - 1)
        cell_count = last_row - first_row + 1
        blocks = (cell_count + _THREADS_PER_BLOCK - 1) // _THREADS_PER_BLOCK
        _fill_diagonal[blocks, _THREADS_PER_BLOCK](
            device_sequence_1,
            device_sequence_2,
            device_matrix,
            device_maximum_score,
            column_count,
            diagonal,
            first_row,
            cell_count,
            config.match,
            config.mismatch,
            config.gap,
        )

    cuda.synchronize()
    return int(device_maximum_score.copy_to_host()[0])
