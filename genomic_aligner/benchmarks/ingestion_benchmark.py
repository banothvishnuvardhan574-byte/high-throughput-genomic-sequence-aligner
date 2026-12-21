"""Benchmark comparing streaming, chunked, and mmap FASTA/FASTQ ingestion."""

from __future__ import annotations

import tempfile
import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path

from genomic_aligner.ingestion import IngestionMethod, ingest_sequences


@dataclass(frozen=True)
class IngestionBenchmarkResult:
    """Measured metrics for a single ingestion method run."""

    method: IngestionMethod
    records_processed: int
    file_size_bytes: int
    elapsed_seconds: float
    peak_memory_kib: float


def benchmark_ingestion_method(
    file_path: str | Path,
    method: IngestionMethod,
    chunk_size: int = 65536,
) -> IngestionBenchmarkResult:
    """Measure execution time, record count, and peak traced memory for one method."""
    path = Path(file_path)
    file_size = path.stat().st_size

    tracemalloc.start()
    start = time.perf_counter()
    count = 0
    try:
        for _ in ingest_sequences(path, method=method, chunk_size=chunk_size):
            count += 1
        elapsed = time.perf_counter() - start
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    return IngestionBenchmarkResult(
        method=method,
        records_processed=count,
        file_size_bytes=file_size,
        elapsed_seconds=elapsed,
        peak_memory_kib=peak_bytes / 1024.0,
    )


def run_benchmark(num_records: int = 10000, chunk_size: int = 65536) -> list[IngestionBenchmarkResult]:
    """Generate a synthetic FASTQ dataset and benchmark all three ingestion methods."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        fq_path = Path(tmp_dir) / "bench.fastq"
        with fq_path.open("w", encoding="utf-8") as handle:
            for idx in range(num_records):
                handle.write(f"@read_{idx}\nACGTACGTACGTACGTACGT\n+\nIIIIIIIIIIIIIIIIIIII\n")

        results: list[IngestionBenchmarkResult] = []
        for method in ("streaming", "chunked", "mmap"):
            results.append(
                benchmark_ingestion_method(fq_path, method=method, chunk_size=chunk_size)
            )
        return results


if __name__ == "__main__":
    bench_results = run_benchmark()
    print(f"File size: {bench_results[0].file_size_bytes:,} bytes")
    for res in bench_results:
        print(
            f"{res.method:<10} | records={res.records_processed} "
            f"| time={res.elapsed_seconds:.4f}s "
            f"| peak_mem={res.peak_memory_kib:.2f} KiB"
        )
