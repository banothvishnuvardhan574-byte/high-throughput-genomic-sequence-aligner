"""Tests for asynchronous CUDA batch execution."""

from __future__ import annotations

import pytest
from numba import cuda

from genomic_aligner.alignment.smith_waterman import smith_waterman
from genomic_aligner.cuda import is_cuda_available
from genomic_aligner.cuda.memory import CUDABufferPool
from genomic_aligner.cuda.smith_waterman_cuda import smith_waterman_batch_cuda

requires_cuda = pytest.mark.skipif(
    not is_cuda_available(), reason="CUDA runtime/hardware unavailable"
)


@requires_cuda
def test_stream_batch_matches_python_and_reports_device_timings() -> None:
    queries = ["ACGTACGT", "TTACGTAA", ""]
    reference = "ACGTACGT"
    stream = cuda.stream()
    timings: dict[str, float] = {}

    with CUDABufferPool(stream=stream) as pool:
        results = smith_waterman_batch_cuda(
            queries,
            reference,
            pool=pool,
            stream=stream,
            timings=timings,
        )

    assert results == [smith_waterman(query, reference) for query in queries]
    assert set(timings) == {"gpu_transfer_seconds", "gpu_kernel_seconds"}
    assert all(seconds >= 0 for seconds in timings.values())
