"""Tests for separated CPU/GPU timing results."""

import pytest
from numba import cuda

from src.benchmark.gpu_benchmark import benchmark_gpu_alignment


@pytest.mark.skipif(not cuda.is_available(), reason="Numba CUDA is unavailable")
def test_gpu_benchmark_reports_separate_execution_phases() -> None:
    timings = benchmark_gpu_alignment(
        "ACGT",
        "AGGT",
        iterations=2,
        batch_pairs=[("ACGT", "ACGT"), ("GATTACA", "GATACA")],
    )

    assert set(timings) == {
        "cpu_seconds",
        "gpu_transfer_seconds",
        "gpu_kernel_seconds",
        "gpu_individual_seconds",
        "gpu_batch_seconds",
    }
    assert all(seconds >= 0 for seconds in timings.values())


@pytest.mark.parametrize("iterations", [0, -1])
def test_gpu_benchmark_rejects_nonpositive_iterations(iterations: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        benchmark_gpu_alignment("ACGT", "ACGT", iterations=iterations)


def test_gpu_benchmark_rejects_empty_sequences() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        benchmark_gpu_alignment("", "ACGT")


def test_gpu_benchmark_rejects_empty_batch() -> None:
    with pytest.raises(ValueError, match="at least one"):
        benchmark_gpu_alignment("ACGT", "ACGT", batch_pairs=[])
