"""End-to-end CPU alignment pipeline benchmark."""

from __future__ import annotations

import tempfile
import time
import tracemalloc
from pathlib import Path

from genomic_aligner.alignment.service import AlignmentService
from genomic_aligner.ingestion.fasta_parser import IngestionMethod


def run_benchmark(
    *,
    num_records: int = 500,
    seq_length: int = 60,
    ref_length: int = 60,
    method: IngestionMethod = "chunked",
) -> dict[str, float | int | str]:
    """Generate a synthetic FASTA dataset and benchmark the full CPU alignment pipeline."""
    query_seq = ("ACGTACGTAC" * ((seq_length // 10) + 1))[:seq_length]
    ref_seq = ("ACGTACGTAC" * ((ref_length // 10) + 1))[:ref_length]

    with tempfile.TemporaryDirectory() as tmp_dir:
        fasta_path = Path(tmp_dir) / "synthetic.fasta"
        with fasta_path.open("w", encoding="utf-8") as fh:
            for idx in range(num_records):
                fh.write(f">rec_{idx}\n{query_seq}\n")

        total_bytes = fasta_path.stat().st_size
        service = AlignmentService(method=method)

        tracemalloc.start()
        start_time = time.perf_counter()
        processed = 0
        for _result in service.iter_align(fasta_path, ref_seq):
            processed += 1
        elapsed = time.perf_counter() - start_time
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    records_per_sec = processed / elapsed if elapsed > 0 else 0.0
    return {
        "method": method,
        "records_processed": processed,
        "input_bytes": total_bytes,
        "elapsed_seconds": elapsed,
        "records_per_second": records_per_sec,
        "peak_memory_kib": peak_bytes / 1024.0,
    }


if __name__ == "__main__":
    for ingestion_method in ("streaming", "chunked", "mmap"):
        stats = run_benchmark(method=ingestion_method)  # type: ignore[arg-type]
        print(
            f"method={stats['method']} "
            f"records={stats['records_processed']} "
            f"input_bytes={stats['input_bytes']} "
            f"time={stats['elapsed_seconds']:.4f}s "
            f"rate={stats['records_per_second']:.2f} rec/s "
            f"peak_mem={stats['peak_memory_kib']:.2f} KiB"
        )
