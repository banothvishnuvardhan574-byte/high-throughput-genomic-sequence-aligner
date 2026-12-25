"""Compare sequential CPU alignment with the concurrent CUDA pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

from genomic_aligner.alignment.service import AlignmentService
from genomic_aligner.cuda.device import require_cuda


def benchmark_pipeline_performance(
    input_path: str | Path,
    reference: str | Path,
    *,
    batch_size: int = 128,
) -> dict[str, int | float]:
    """Measure sequential and concurrent throughput and verify identical results."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise TypeError("batch_size must be an integer")
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    require_cuda()

    cpu_service = AlignmentService(backend="cpu", batch_size=batch_size)
    started = perf_counter()
    cpu_results = cpu_service.align_file(input_path, reference)
    sequential_seconds = perf_counter() - started

    gpu_service = AlignmentService(backend="gpu", batch_size=batch_size)
    concurrent_timings: dict[str, float] = {}
    started = perf_counter()
    gpu_results = gpu_service.align_file_concurrent(
        input_path,
        reference,
        timings=concurrent_timings,
    )
    concurrent_seconds = perf_counter() - started

    if gpu_results != cpu_results:
        raise RuntimeError(
            "Concurrent CUDA alignment results do not match sequential CPU results"
        )

    sequence_count = len(cpu_results)
    return {
        "sequence_count": sequence_count,
        "sequential_total_seconds": sequential_seconds,
        "concurrent_total_seconds": concurrent_seconds,
        "sequential_sequences_per_second": (
            sequence_count / sequential_seconds if sequential_seconds else 0.0
        ),
        "concurrent_sequences_per_second": (
            sequence_count / concurrent_seconds if concurrent_seconds else 0.0
        ),
        "cpu_preparation_seconds": concurrent_timings["cpu_preparation_seconds"],
        "gpu_transfer_seconds": concurrent_timings["gpu_transfer_seconds"],
        "gpu_execution_seconds": concurrent_timings["gpu_kernel_seconds"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="FASTA or FASTQ query file")
    parser.add_argument("reference", help="Reference sequence or FASTA/FASTQ path")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    print(
        json.dumps(
            benchmark_pipeline_performance(
                args.input,
                args.reference,
                batch_size=args.batch_size,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
