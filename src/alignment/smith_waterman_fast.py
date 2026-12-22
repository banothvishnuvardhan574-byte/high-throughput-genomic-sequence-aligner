"""Accelerated Smith-Waterman local DNA sequence alignment.

Uses Numba JIT compilation when available and falls back cleanly to a
contiguous NumPy `int32` implementation when Numba cannot be loaded
(for example, under Windows Application Control policies).
"""

from __future__ import annotations

import numpy as np

from src.alignment.results import AlignmentResult
from src.alignment.scoring import ScoringConfig
from src.ingestion.validator import validate_dna_sequence


def _fill_dp_matrix_numpy(
    seq_1: np.ndarray,
    seq_2: np.ndarray,
    match_score: int,
    mismatch_score: int,
    gap_score: int,
) -> tuple[np.ndarray, int, int, int]:
    """Compute the Smith-Waterman DP matrix using a contiguous int32 array."""
    rows = int(seq_1.shape[0])
    cols = int(seq_2.shape[0])
    matrix = np.zeros((rows + 1, cols + 1), dtype=np.int32)

    best_score = 0
    best_row = 0
    best_col = 0

    for i in range(1, rows + 1):
        b1 = int(seq_1[i - 1])
        prev_row = matrix[i - 1]
        curr_row = matrix[i]
        for j in range(1, cols + 1):
            sub = match_score if b1 == int(seq_2[j - 1]) else mismatch_score
            diag = int(prev_row[j - 1]) + sub
            up = int(prev_row[j]) + gap_score
            left = int(curr_row[j - 1]) + gap_score

            val = 0
            if diag > val:
                val = diag
            if up > val:
                val = up
            if left > val:
                val = left

            curr_row[j] = val
            if val > best_score:
                best_score = val
                best_row = i
                best_col = j

    return matrix, best_score, best_row, best_col


try:
    from numba import njit

    @njit(cache=True)
    def _fill_dp_matrix_numba(
        seq_1: np.ndarray,
        seq_2: np.ndarray,
        match_score: int,
        mismatch_score: int,
        gap_score: int,
    ) -> tuple[np.ndarray, int, int, int]:
        rows = seq_1.shape[0]
        cols = seq_2.shape[0]
        matrix = np.zeros((rows + 1, cols + 1), dtype=np.int32)

        best_score = 0
        best_row = 0
        best_col = 0

        for i in range(1, rows + 1):
            b1 = seq_1[i - 1]
            for j in range(1, cols + 1):
                sub = match_score if b1 == seq_2[j - 1] else mismatch_score
                diag = matrix[i - 1, j - 1] + sub
                up = matrix[i - 1, j] + gap_score
                left = matrix[i, j - 1] + gap_score

                val = 0
                if diag > val:
                    val = diag
                if up > val:
                    val = up
                if left > val:
                    val = left

                matrix[i, j] = val
                if val > best_score:
                    best_score = val
                    best_row = i
                    best_col = j

        return matrix, best_score, best_row, best_col

    _fill_dp_matrix = _fill_dp_matrix_numba
    ACTIVE_BACKEND = "numba"
except (ImportError, OSError):
    _fill_dp_matrix = _fill_dp_matrix_numpy
    ACTIVE_BACKEND = "numpy"


def _traceback_numpy(
    normalized_1: str,
    normalized_2: str,
    matrix: np.ndarray,
    best_score: int,
    row_index: int,
    column_index: int,
    config: ScoringConfig,
) -> tuple[str, str, int]:
    """Recover the highest-scoring local alignment matching reference tie-breaking."""
    if best_score == 0:
        return "", "", 0

    aligned_1: list[str] = []
    aligned_2: list[str] = []

    while row_index > 0 and column_index > 0 and matrix[row_index, column_index] > 0:
        current_score = int(matrix[row_index, column_index])
        base_1 = normalized_1[row_index - 1]
        base_2 = normalized_2[column_index - 1]
        sub = config.match if base_1 == base_2 else config.mismatch

        if current_score == int(matrix[row_index - 1, column_index - 1]) + sub:
            aligned_1.append(base_1)
            aligned_2.append(base_2)
            row_index -= 1
            column_index -= 1
        elif current_score == int(matrix[row_index - 1, column_index]) + config.gap:
            aligned_1.append(base_1)
            aligned_2.append("-")
            row_index -= 1
        elif current_score == int(matrix[row_index, column_index - 1]) + config.gap:
            aligned_1.append("-")
            aligned_2.append(base_2)
            column_index -= 1
        else:
            raise ValueError("Scoring matrix is inconsistent with the scoring config")

    return "".join(reversed(aligned_1)), "".join(reversed(aligned_2)), best_score


def smith_waterman_fast(
    sequence_1: str,
    sequence_2: str,
    scoring: ScoringConfig | None = None,
) -> AlignmentResult:
    """Return the best local alignment using the fastest available backend."""
    normalized_1 = validate_dna_sequence(
        sequence_1, allow_iupac=True, allow_empty=True
    )
    normalized_2 = validate_dna_sequence(
        sequence_2, allow_iupac=True, allow_empty=True
    )
    config = scoring if scoring is not None else ScoringConfig()

    if not normalized_1 or not normalized_2:
        return AlignmentResult(0, "", "")

    seq_1 = np.frombuffer(normalized_1.encode("ascii"), dtype=np.uint8)
    seq_2 = np.frombuffer(normalized_2.encode("ascii"), dtype=np.uint8)

    matrix, best_score, best_row, best_col = _fill_dp_matrix(
        seq_1,
        seq_2,
        config.match,
        config.mismatch,
        config.gap,
    )
    aligned_1, aligned_2, score = _traceback_numpy(
        normalized_1,
        normalized_2,
        matrix,
        int(best_score),
        int(best_row),
        int(best_col),
        config,
    )
    return AlignmentResult(score, aligned_1, aligned_2)
