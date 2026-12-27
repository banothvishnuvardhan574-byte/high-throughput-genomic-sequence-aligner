"""Benchmark comparing sequential CPU, concurrent CPU, GPU batch, and orchestrated execution."""

from __future__ import annotations

import tempfile
import time
import tracemalloc
from pathlib import Path

from genomic_aligner.alignment.service import AlignmentService
from genomic_aligner.cuda import is_cuda_available
from genomic_aligner.orchestration import OrchestratedAligner, OrchestrationConfig


def _create_dataset(path: Path, num_records: int, seq_length: int) -> Path:
    pattern = "ACGTACGTAC"
    seq = (pattern * ((seq_length // len(pattern)) + 1))[:seq_length]
    with path.open("w", encoding="utf-8") as fh:
        for i in range(num_records):
            fh.write(f">read_{i:05d}\n{seq}\n")
    return path


def run_benchmark(num_records: int = 300, seq_length: int = 100) -> list[dict[str, object]]:
    """Run all four execution modes on a reproducible FASTA dataset."""
    rows: list[dict[str, object]] = []
    reference = "ACGTACGTAC" * (seq_length // 10)

    with tempfile.TemporaryDirectory() as tmpdir:
        fasta_path = _create_dataset(Path(tmpdir) / "bench.fasta", num_records, seq_length)

        # 1. Sequential CPU (AlignmentService)
        tracemalloc.start()
        t0 = time.perf_counter()
        seq_results = AlignmentService(backend="cpu").align_file(fasta_path, reference)
        t_seq = time.perf_counter() - t0
        _, seq_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rows.append(
            {
                "mode": "sequential_cpu",
                "batch_size": 1,
                "records": len(seq_results),
                "seconds": round(t_seq, 4),
                "records_per_sec": round(len(seq_results) / t_seq, 2),
                "avg_batch_s": None,
                "peak_kib": round(seq_peak / 1024.0, 2),
            }
        )

        for batch_size in (64, 256):
            # 2. Concurrent CPU (OrchestratedAligner, backend="cpu")
            cfg_cpu = OrchestrationConfig(
                backend="cpu",
                cpu_workers=4,
                batch_size=batch_size,
                prefetch_batches=2,
                track_memory=True,
            )
            res_cpu, m_cpu = OrchestratedAligner(cfg_cpu).align_file(fasta_path, reference)
            rows.append(
                {
                    "mode": "concurrent_cpu",
                    "batch_size": batch_size,
                    "records": len(res_cpu),
                    "seconds": round(m_cpu.elapsed_seconds, 4),
                    "records_per_sec": round(m_cpu.records_per_second, 2),
                    "avg_batch_s": round(m_cpu.avg_batch_seconds, 4),
                    "peak_kib": round(m_cpu.peak_memory_kib or 0.0, 2),
                }
            )

            if is_cuda_available():
                # 3. GPU batch (AlignmentService, backend="gpu")
                tracemalloc.start()
                t0 = time.perf_counter()
                res_gpu_svc = AlignmentService(
                    backend="gpu", batch_size=batch_size
                ).align_file(fasta_path, reference)
                t_gpu_svc = time.perf_counter() - t0
                _, gpu_svc_peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                rows.append(
                    {
                        "mode": "gpu_batch_service",
                        "batch_size": batch_size,
                        "records": len(res_gpu_svc),
                        "seconds": round(t_gpu_svc, 4),
                        "records_per_sec": round(len(res_gpu_svc) / t_gpu_svc, 2),
                        "avg_batch_s": None,
                        "peak_kib": round(gpu_svc_peak / 1024.0, 2),
                    }
                )

                # 4. Complete orchestrated execution (OrchestratedAligner, backend="auto")
                cfg_orch = OrchestrationConfig(
                    backend="auto",
                    cpu_workers=4,
                    batch_size=batch_size,
                    prefetch_batches=2,
                    track_memory=True,
                )
                res_orch, m_orch = OrchestratedAligner(cfg_orch).align_file(fasta_path, reference)
                rows.append(
                    {
                        "mode": f"orchestrated_{m_orch.backend_used}",
                        "batch_size": batch_size,
                        "records": len(res_orch),
                        "seconds": round(m_orch.elapsed_seconds, 4),
                        "records_per_sec": round(m_orch.records_per_second, 2),
                        "avg_batch_s": round(m_orch.avg_batch_seconds, 4),
                        "peak_kib": round(m_orch.peak_memory_kib or 0.0, 2),
                    }
                )

    return rows


if __name__ == "__main__":
    for row in run_benchmark():
        print(row)
