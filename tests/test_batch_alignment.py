"""Tests for sequential batches using reusable GPU buffers."""

import pytest
from numba import cuda

from src.alignment import smith_waterman
from src.alignment.gpu_smith_waterman import (
    GPUWorkspace,
    smith_waterman_gpu_batch,
)


@pytest.mark.skipif(not cuda.is_available(), reason="Numba CUDA is unavailable")
def test_batch_scores_match_python_for_different_sequence_lengths() -> None:
    pairs = [
        ("ACGT", "ACGT"),
        ("GATTACA", "GATACA"),
        ("AC", "ACGTACGT"),
        ("AAAA", "TTTT"),
    ]

    scores = smith_waterman_gpu_batch(pairs)

    assert scores == [smith_waterman(*pair).score for pair in pairs]


def test_empty_batch_returns_no_scores_without_cuda() -> None:
    assert smith_waterman_gpu_batch([]) == []


@pytest.mark.skipif(not cuda.is_available(), reason="Numba CUDA is unavailable")
def test_batch_reuses_workspace_for_repeated_reference_sequence() -> None:
    workspace = GPUWorkspace()

    scores = smith_waterman_gpu_batch(
        [("ACGT", "ACGT"), ("ACGT", "AGGT")],
        workspace=workspace,
    )

    assert scores == [
        smith_waterman("ACGT", "ACGT").score,
        smith_waterman("ACGT", "AGGT").score,
    ]
    assert workspace._last_transfer_bytes == 4
