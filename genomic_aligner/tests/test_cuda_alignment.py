"""Tests for CUDA Smith-Waterman alignment, device detection, and CPU fallback."""

from __future__ import annotations

import pytest

from genomic_aligner.alignment.service import AlignmentService
from genomic_aligner.alignment.smith_waterman import ScoringConfig, smith_waterman
from genomic_aligner.cuda import (
    CUDABufferPool,
    CUDANotAvailableError,
    align_batch_with_backend,
    align_with_backend,
    cuda_unavailable_reason,
    get_cuda_device_info,
    is_cuda_available,
    require_cuda,
    smith_waterman_batch_cuda,
    smith_waterman_cuda,
)

requires_cuda = pytest.mark.skipif(
    not is_cuda_available(),
    reason=cuda_unavailable_reason() or "CUDA runtime/hardware unavailable",
)


def test_cuda_availability_detection_returns_consistent_types() -> None:
    available = is_cuda_available()
    assert isinstance(available, bool)
    reason = cuda_unavailable_reason()
    info = get_cuda_device_info()
    if available:
        assert reason is None
        assert info is not None
        assert info.name
    else:
        assert isinstance(reason, str) and len(reason) > 0
        assert info is None


def test_cpu_backend_matches_baseline() -> None:
    res = align_with_backend("TTACGTACGTAA", "ACGTACGT", backend="cpu")
    baseline = smith_waterman("TTACGTACGTAA", "ACGTACGT")
    assert res == baseline


def test_auto_backend_falls_back_to_cpu_when_cuda_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    sw_cuda_mod = importlib.import_module("genomic_aligner.cuda.smith_waterman_cuda")
    monkeypatch.setattr(sw_cuda_mod, "is_cuda_available", lambda: False)
    results, used_backend = align_batch_with_backend(
        ["ACGTACGT", "TTTT"],
        "ACGTACGT",
        backend="auto",
    )
    assert used_backend == "cpu"
    assert results[0].score == 16
    assert results[1].score == 2


def test_explicit_gpu_backend_raises_when_cuda_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "genomic_aligner.cuda.device.cuda_unavailable_reason",
        lambda: "Mocked: CUDA unavailable",
    )
    with pytest.raises(CUDANotAvailableError, match="Mocked: CUDA unavailable"):
        require_cuda()

    with pytest.raises(CUDANotAvailableError):
        align_with_backend("ACGT", "ACGT", backend="gpu")


def test_cuda_buffer_pool_raises_when_cuda_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "genomic_aligner.cuda.device.cuda_unavailable_reason",
        lambda: "Mocked: CUDA unavailable",
    )
    with CUDABufferPool() as pool:
        with pytest.raises(CUDANotAvailableError):
            pool.ensure_array("test", (4,), "int32")


def test_invalid_backend_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Unsupported backend"):
        align_with_backend("ACGT", "ACGT", backend="tpu")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Unsupported backend"):
        AlignmentService(backend="tpu")  # type: ignore[arg-type]


@requires_cuda
def test_gpu_alignment_matches_cpu_across_lengths_and_scoring() -> None:
    queries = [
        "",
        "A",
        "ACGTACGT",
        "TTACGTACGTAA",
        "GGGGACGTCCCC",
        "ACGT" * 25,
    ]
    reference = "ACGTACGT"
    for cfg in (
        ScoringConfig(match=2, mismatch=-1, gap=-2),
        ScoringConfig(match=3, mismatch=-2, gap=-3),
    ):
        gpu_results = smith_waterman_batch_cuda(
            queries,
            reference,
            match=cfg.match,
            mismatch=cfg.mismatch,
            gap=cfg.gap,
        )
        for q, gpu_res in zip(queries, gpu_results):
            cpu_res = smith_waterman(
                q,
                reference,
                match=cfg.match,
                mismatch=cfg.mismatch,
                gap=cfg.gap,
            )
            assert gpu_res.score == cpu_res.score
            assert gpu_res == cpu_res


@requires_cuda
def test_gpu_single_alignment_and_invalid_input() -> None:
    res = smith_waterman_cuda("ACGTACGT", "ACGTACGT")
    assert res.score == 16
    with pytest.raises(ValueError):
        smith_waterman_cuda("ACGT123", "ACGT")
