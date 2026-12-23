"""Tests for reusable CUDA alignment buffers."""

import pytest
from numba import cuda

from src.alignment import smith_waterman
from src.alignment.gpu_smith_waterman import GPUWorkspace


pytestmark = pytest.mark.skipif(
    not cuda.is_available(), reason="Numba CUDA is unavailable"
)


def test_workspace_reuses_buffers_for_inputs_within_capacity() -> None:
    workspace = GPUWorkspace()

    assert workspace.score("ACGT", "ACGT") == smith_waterman(
        "ACGT", "ACGT"
    ).score
    buffers = (
        workspace._device_sequence_1,
        workspace._device_sequence_2,
        workspace._device_matrix,
        workspace._device_maximum_score,
    )

    assert workspace.score("AC", "AC") == smith_waterman("AC", "AC").score
    current_buffers = (
        workspace._device_sequence_1,
        workspace._device_sequence_2,
        workspace._device_matrix,
        workspace._device_maximum_score,
    )
    assert all(
        current is original
        for current, original in zip(current_buffers, buffers)
    )


def test_workspace_grows_buffers_for_longer_sequences() -> None:
    workspace = GPUWorkspace()
    workspace.score("AC", "AC")
    old_matrix = workspace._device_matrix

    assert workspace.score("ACGTACGT", "ACGTACGT") == smith_waterman(
        "ACGTACGT", "ACGTACGT"
    ).score
    assert workspace._device_matrix is not old_matrix
    assert workspace._matrix_capacity >= 81


def test_workspace_skips_transfers_for_sequences_already_on_device() -> None:
    workspace = GPUWorkspace()

    workspace.score("ACGT", "TGCA")
    assert workspace._last_transfer_bytes == 8

    workspace.score("ACGT", "TGCA")
    assert workspace._last_transfer_bytes == 0

    workspace.score("ACGT", "AAAA")
    assert workspace._last_transfer_bytes == 4
