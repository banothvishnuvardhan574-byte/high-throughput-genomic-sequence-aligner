"""Tests for sequential-versus-concurrent pipeline benchmark reporting."""

from __future__ import annotations

from pathlib import Path

import pytest

from genomic_aligner.alignment.service import (
    AlignmentService,
    StructuredAlignmentResult,
)
from genomic_aligner.alignment import service as service_module
from genomic_aligner.benchmarks import concurrent_pipeline_benchmark


def _write_fasta(path: Path) -> Path:
    path.write_text(
        ">read-1\nACGTAC\n>read-2\nTTACGT\n",
        encoding="utf-8",
    )
    return path


def test_benchmark_reports_throughput_phases_and_checks_result_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_path = _write_fasta(tmp_path / "reads.fasta")

    def fake_concurrent(
        self: AlignmentService,
        input_path: str | Path,
        reference: str | Path,
        *,
        timings: dict[str, float] | None = None,
        **kwargs: object,
    ) -> list[StructuredAlignmentResult]:
        if timings is not None:
            timings.update(
                {
                    "cpu_preparation_seconds": 0.01,
                    "gpu_transfer_seconds": 0.02,
                    "gpu_kernel_seconds": 0.03,
                }
            )
        return AlignmentService(backend="cpu").align_file(input_path, reference)

    monkeypatch.setattr(concurrent_pipeline_benchmark, "require_cuda", lambda: None)
    monkeypatch.setattr(
        service_module.AlignmentService,
        "align_file_concurrent",
        fake_concurrent,
    )

    measurements = concurrent_pipeline_benchmark.benchmark_pipeline_performance(
        input_path,
        "ACGTAC",
        batch_size=1,
    )

    assert measurements["sequence_count"] == 2
    assert measurements["sequential_total_seconds"] >= 0
    assert measurements["concurrent_total_seconds"] >= 0
    assert measurements["sequential_sequences_per_second"] > 0
    assert measurements["concurrent_sequences_per_second"] > 0
    assert measurements["cpu_preparation_seconds"] == 0.01
    assert measurements["gpu_transfer_seconds"] == 0.02
    assert measurements["gpu_execution_seconds"] == 0.03


def test_benchmark_rejects_mismatched_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_path = _write_fasta(tmp_path / "reads.fasta")
    monkeypatch.setattr(concurrent_pipeline_benchmark, "require_cuda", lambda: None)
    monkeypatch.setattr(
        service_module.AlignmentService,
        "align_file_concurrent",
        lambda *args, **kwargs: [],
    )

    with pytest.raises(RuntimeError, match="do not match"):
        concurrent_pipeline_benchmark.benchmark_pipeline_performance(
            input_path,
            "ACGTAC",
        )


@pytest.mark.parametrize("batch_size", [0, -1, True])
def test_benchmark_rejects_invalid_batch_size(batch_size: object) -> None:
    with pytest.raises((TypeError, ValueError), match="batch_size"):
        concurrent_pipeline_benchmark.benchmark_pipeline_performance(
            "reads.fasta",
            "ACGT",
            batch_size=batch_size,
        )
