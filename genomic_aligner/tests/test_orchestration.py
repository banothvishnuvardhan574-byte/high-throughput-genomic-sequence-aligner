"""Comprehensive tests for CPU/GPU parallel orchestration."""

from __future__ import annotations

from pathlib import Path

import pytest

from genomic_aligner.alignment.service import AlignmentService
from genomic_aligner.cuda import CUDANotAvailableError, is_cuda_available
from genomic_aligner.orchestration import (
    AsyncBatchPrefetcher,
    OrchestratedAligner,
    OrchestrationConfig,
)

requires_cuda = pytest.mark.skipif(
    not is_cuda_available(),
    reason="CUDA runtime/hardware unavailable",
)


def _write_fasta(path: Path, count: int, seq_fn=None) -> Path:
    lines: list[str] = []
    for i in range(count):
        seq = seq_fn(i) if seq_fn is not None else "ACGTACGT"
        lines.append(f">read_{i:04d} desc_{i}\n{seq}\n")
    path.write_text("".join(lines), encoding="utf-8")
    return path


def test_cpu_only_execution_and_ordering(tmp_path: Path) -> None:
    fasta = _write_fasta(
        tmp_path / "reads.fasta",
        25,
        lambda i: ("ACGTACGT" if i % 2 == 0 else "TTTTACGT"),
    )
    cfg = OrchestrationConfig(
        backend="cpu",
        cpu_workers=3,
        batch_size=7,
        prefetch_batches=2,
        track_memory=True,
    )
    aligner = OrchestratedAligner(cfg)
    results, metrics = aligner.align_file(fasta, "ACGTACGT")

    assert len(results) == 25
    assert [r.record_id for r in results] == [f"read_{i:04d}" for i in range(25)]
    assert metrics.total_records == 25
    assert metrics.total_batches == 4
    assert metrics.backend_used == "cpu"
    assert metrics.fallback_count == 0
    assert metrics.peak_memory_kib is not None and metrics.peak_memory_kib > 0

    baseline = AlignmentService(backend="cpu").align_file(fasta, "ACGTACGT")
    assert results == baseline


@requires_cuda
def test_gpu_execution_and_cpu_consistency(tmp_path: Path) -> None:
    fasta = _write_fasta(
        tmp_path / "gpu_reads.fasta",
        30,
        lambda i: ("TTACGTACGTAA" if i % 3 == 0 else "GGGGACGTCCCC"),
    )
    gpu_aligner = OrchestratedAligner(
        OrchestrationConfig(backend="gpu", batch_size=8, prefetch_batches=2)
    )
    cpu_aligner = OrchestratedAligner(
        OrchestrationConfig(backend="cpu", cpu_workers=2, batch_size=8, prefetch_batches=2)
    )

    gpu_results, gpu_metrics = gpu_aligner.align_file(fasta, "ACGTACGT")
    cpu_results, _ = cpu_aligner.align_file(fasta, "ACGTACGT")

    assert gpu_metrics.backend_used == "gpu"
    assert gpu_metrics.total_records == 30
    assert gpu_results == cpu_results


def test_auto_fallback_when_cuda_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fasta = _write_fasta(tmp_path / "fallback.fasta", 10)
    monkeypatch.setattr(
        "genomic_aligner.orchestration.pipeline.is_cuda_available",
        lambda: False,
    )
    aligner = OrchestratedAligner(OrchestrationConfig(backend="auto", batch_size=4))
    results, metrics = aligner.align_file(fasta, "ACGTACGT")

    assert len(results) == 10
    assert metrics.backend_used == "cpu"
    assert all(r.score == 16 for r in results)


def test_auto_fallback_when_gpu_batch_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fasta = _write_fasta(tmp_path / "gpu_err.fasta", 6)
    monkeypatch.setattr(
        "genomic_aligner.orchestration.pipeline.is_cuda_available",
        lambda: True,
    )

    def _boom(*args, **kwargs):
        raise RuntimeError("Simulated GPU kernel failure")

    monkeypatch.setattr(
        "genomic_aligner.orchestration.pipeline.align_batch_with_backend",
        _boom,
    )
    aligner = OrchestratedAligner(OrchestrationConfig(backend="auto", batch_size=3))
    results, metrics = aligner.align_file(fasta, "ACGTACGT")

    assert len(results) == 6
    assert metrics.fallback_count == 2
    assert metrics.backend_used == "cpu"
    assert all(r.score == 16 for r in results)


def test_explicit_gpu_raises_when_cuda_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fasta = _write_fasta(tmp_path / "explicit_gpu.fasta", 4)
    monkeypatch.setattr(
        "genomic_aligner.orchestration.pipeline.is_cuda_available",
        lambda: False,
    )
    aligner = OrchestratedAligner(OrchestrationConfig(backend="gpu"))
    with pytest.raises(CUDANotAvailableError):
        aligner.align_file(fasta, "ACGTACGT")


@pytest.mark.parametrize("method", ["streaming", "chunked", "mmap"])
@pytest.mark.parametrize("batch_size", [1, 5, 16])
def test_ingestion_methods_and_batch_sizes(
    tmp_path: Path, method: str, batch_size: int
) -> None:
    fasta = _write_fasta(tmp_path / f"{method}_{batch_size}.fasta", 13)
    cfg = OrchestrationConfig(
        backend="cpu",
        method=method,  # type: ignore[arg-type]
        chunk_size=64,
        batch_size=batch_size,
        prefetch_batches=2,
    )
    results, metrics = OrchestratedAligner(cfg).align_file(fasta, "ACGTACGT")
    assert len(results) == 13
    assert metrics.total_records == 13


def test_empty_input_file(tmp_path: Path) -> None:
    empty_fasta = tmp_path / "empty.fasta"
    empty_fasta.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="No FASTA records found"):
        OrchestratedAligner(
            OrchestrationConfig(backend="cpu")
        ).align_file(empty_fasta, "ACGTACGT")


def test_invalid_sequence_raises_and_cleans_up(tmp_path: Path) -> None:
    bad_fasta = _write_fasta(tmp_path / "bad.fasta", 3, lambda i: "ACGT123" if i == 1 else "ACGT")
    aligner = OrchestratedAligner(OrchestrationConfig(backend="cpu", batch_size=2))
    with pytest.raises(ValueError):
        aligner.align_file(bad_fasta, "ACGTACGT")


def test_worker_exception_propagates_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fasta = _write_fasta(tmp_path / "worker_err.fasta", 5)

    def _fail_worker(*args, **kwargs):
        raise RuntimeError("Worker boom")

    monkeypatch.setattr(
        "genomic_aligner.orchestration.pipeline._align_single_cpu",
        _fail_worker,
    )
    aligner = OrchestratedAligner(OrchestrationConfig(backend="cpu", cpu_workers=2, batch_size=2))
    with pytest.raises(RuntimeError, match="Worker boom"):
        aligner.align_file(fasta, "ACGTACGT")


def test_prefetcher_early_close_releases_thread(tmp_path: Path) -> None:
    fasta = _write_fasta(tmp_path / "large_prefetch.fasta", 100)
    with AsyncBatchPrefetcher(fasta, batch_size=5, prefetch_batches=2) as prefetcher:
        it = iter(prefetcher)
        first_batch = next(it)
        assert len(first_batch) == 5
    assert prefetcher._thread is not None
    assert not prefetcher._thread.is_alive()


def test_large_input_file_orchestration(tmp_path: Path) -> None:
    fasta = _write_fasta(tmp_path / "large.fasta", 300, lambda i: "ACGT" * 10)
    cfg = OrchestrationConfig(
        backend="auto",
        cpu_workers=4,
        batch_size=64,
        prefetch_batches=2,
    )
    results, metrics = OrchestratedAligner(cfg).align_file(fasta, "ACGT" * 5)
    assert len(results) == 300
    assert metrics.total_records == 300
    assert all(r.score == 40 for r in results)
