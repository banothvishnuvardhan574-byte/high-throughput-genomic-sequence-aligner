"""CUDA score calculation for Smith-Waterman local DNA alignment."""

import threading
from collections.abc import Iterable
from typing import Any

import numpy as np
from numba import cuda

from src.alignment.scoring import ScoringConfig
from src.ingestion.validator import validate_dna_sequence


_THREADS_PER_BLOCK = 128


@cuda.jit
def _initialize_boundaries(
    score_matrix, maximum_score, row_count, column_count
):
    offset = cuda.grid(1)
    if offset == 0:
        maximum_score[0] = 0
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


class GPUWorkspace:
    """Reusable device buffers for sequential Smith-Waterman score calculations."""

    def __init__(self) -> None:
        self._device_sequence_1: Any | None = None
        self._device_sequence_2: Any | None = None
        self._device_matrix: Any | None = None
        self._device_maximum_score: Any | None = None
        self._sequence_1_capacity = 0
        self._sequence_2_capacity = 0
        self._matrix_capacity = 0
        self._uploaded_sequence_1: str | None = None
        self._uploaded_sequence_2: str | None = None
        self._last_transfer_bytes = 0

    def _ensure_capacity(
        self, sequence_1_length: int, sequence_2_length: int
    ) -> None:
        if self._device_sequence_1 is None or (
            self._sequence_1_capacity < sequence_1_length
        ):
            self._device_sequence_1 = cuda.device_array(
                sequence_1_length, dtype=np.uint8
            )
            self._sequence_1_capacity = sequence_1_length
            self._uploaded_sequence_1 = None
        if self._device_sequence_2 is None or (
            self._sequence_2_capacity < sequence_2_length
        ):
            self._device_sequence_2 = cuda.device_array(
                sequence_2_length, dtype=np.uint8
            )
            self._sequence_2_capacity = sequence_2_length
            self._uploaded_sequence_2 = None

        matrix_capacity = (sequence_1_length + 1) * (sequence_2_length + 1)
        if self._device_matrix is None or self._matrix_capacity < matrix_capacity:
            self._device_matrix = cuda.device_array(
                matrix_capacity, dtype=np.int32
            )
            self._matrix_capacity = matrix_capacity
        if self._device_maximum_score is None:
            self._device_maximum_score = cuda.device_array(1, dtype=np.int32)

    def _upload_encoded_sequences(
        self,
        sequence_1: str,
        sequence_2: str,
        encoded_1: np.ndarray,
        encoded_2: np.ndarray,
        *,
        force: bool = False,
    ) -> None:
        self._last_transfer_bytes = 0
        if force or sequence_1 != self._uploaded_sequence_1:
            self._device_sequence_1[: len(encoded_1)].copy_to_device(encoded_1)
            self._uploaded_sequence_1 = sequence_1
            self._last_transfer_bytes += encoded_1.nbytes
        if force or sequence_2 != self._uploaded_sequence_2:
            self._device_sequence_2[: len(encoded_2)].copy_to_device(encoded_2)
            self._uploaded_sequence_2 = sequence_2
            self._last_transfer_bytes += encoded_2.nbytes

    def _upload_sequences(
        self, sequence_1: str, sequence_2: str, *, force: bool = False
    ) -> None:
        encoded_1 = np.frombuffer(sequence_1.encode("ascii"), dtype=np.uint8)
        encoded_2 = np.frombuffer(sequence_2.encode("ascii"), dtype=np.uint8)
        self._upload_encoded_sequences(
            sequence_1, sequence_2, encoded_1, encoded_2, force=force
        )

    def _launch(
        self,
        sequence_1_length: int,
        sequence_2_length: int,
        config: ScoringConfig,
    ) -> None:
        row_count = sequence_1_length + 1
        column_count = sequence_2_length + 1
        boundary_count = max(row_count, column_count)
        boundary_blocks = (
            boundary_count + _THREADS_PER_BLOCK - 1
        ) // _THREADS_PER_BLOCK
        _initialize_boundaries[boundary_blocks, _THREADS_PER_BLOCK](
            self._device_matrix,
            self._device_maximum_score,
            row_count,
            column_count,
        )

        for diagonal in range(2, row_count + column_count - 1):
            first_row = max(1, diagonal - sequence_2_length)
            last_row = min(sequence_1_length, diagonal - 1)
            cell_count = last_row - first_row + 1
            blocks = (
                cell_count + _THREADS_PER_BLOCK - 1
            ) // _THREADS_PER_BLOCK
            _fill_diagonal[blocks, _THREADS_PER_BLOCK](
                self._device_sequence_1,
                self._device_sequence_2,
                self._device_matrix,
                self._device_maximum_score,
                column_count,
                diagonal,
                first_row,
                cell_count,
                config.match,
                config.mismatch,
                config.gap,
            )

    def score(
        self,
        sequence_1: str,
        sequence_2: str,
        scoring: ScoringConfig | None = None,
    ) -> int:
        """Return a score and skip uploads when the same inputs remain on device."""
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
        self._ensure_capacity(len(normalized_1), len(normalized_2))
        self._upload_sequences(normalized_1, normalized_2)
        self._launch(len(normalized_1), len(normalized_2), config)
        cuda.synchronize()
        return int(self._device_maximum_score.copy_to_host()[0])


_DEFAULT_WORKSPACE = GPUWorkspace()
_DEFAULT_WORKSPACE_LOCK = threading.Lock()


def smith_waterman_gpu_score(
    sequence_1: str,
    sequence_2: str,
    scoring: ScoringConfig | None = None,
    *,
    workspace: GPUWorkspace | None = None,
) -> int:
    """Return a Smith-Waterman score, reusing device buffers across calls."""
    if workspace is not None:
        return workspace.score(sequence_1, sequence_2, scoring)

    with _DEFAULT_WORKSPACE_LOCK:
        return _DEFAULT_WORKSPACE.score(sequence_1, sequence_2, scoring)


def smith_waterman_gpu_batch(
    sequence_pairs: Iterable[tuple[str, str]],
    scoring: ScoringConfig | None = None,
    *,
    workspace: GPUWorkspace | None = None,
) -> list[int]:
    """Return scores for sequence pairs, reusing one workspace sequentially."""
    if workspace is not None:
        return [
            workspace.score(sequence_1, sequence_2, scoring)
            for sequence_1, sequence_2 in sequence_pairs
        ]

    with _DEFAULT_WORKSPACE_LOCK:
        return [
            _DEFAULT_WORKSPACE.score(sequence_1, sequence_2, scoring)
            for sequence_1, sequence_2 in sequence_pairs
        ]
