"""CPU vs GPU Smith-Waterman alignment benchmark."""

from __future__ import annotations

import time
import tracemalloc

from genomic_aligner.cuda import (
    CUDABufferPool,
    align_batch_with_backend,
    cuda_unavailable_reason,
    get_cuda_device_info,
    is_cuda_available,
)


def benchmark_workload(num_pairs: int, seq_length: int) -> dict[str, float | int | str]:
    """Benchmark CPU (and GPU if available) on identical synthetic sequence pairs."""
    query = ("ACGTACGTAC" * ((seq_length // 10) + 1))[:seq_length]
    ref = ("ACGTACGTAC" * ((seq_length // 10) + 1))[:seq_length]
    queries = [query] * num_pairs

    tracemalloc.start()
    cpu_start = time.perf_counter()
    align_batch_with_backend(queries, ref, backend="cpu")
    cpu_elapsed = time.perf_counter() - cpu_start
    _, cpu_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    result: dict[str, float | int | str] = {
        "num_pairs": num_pairs,
        "seq_length": seq_length,
        "cpu_seconds": cpu_elapsed,
        "cpu_alignments_per_sec": num_pairs / cpu_elapsed if cpu_elapsed > 0 else 0.0,
        "cpu_peak_kib": cpu_peak / 1024.0,
    }

    if is_cuda_available():
        with CUDABufferPool() as pool:
            # Warmup JIT compilation
            align_batch_with_backend(queries[:1], ref, backend="gpu", pool=pool)
            gpu_start = time.perf_counter()
            align_batch_with_backend(queries, ref, backend="gpu", pool=pool)
            gpu_elapsed = time.perf_counter() - gpu_start
        result["gpu_seconds"] = gpu_elapsed
        result["gpu_alignments_per_sec"] = num_pairs / gpu_elapsed if gpu_elapsed > 0 else 0.0
    else:
        result["gpu_status"] = cuda_unavailable_reason() or "unavailable"

    return result


if __name__ == "__main__":
    dev_info = get_cuda_device_info()
    print("CUDA Device:", dev_info if dev_info is not None else cuda_unavailable_reason())
    for pairs, length in ((50, 50), (250, 100)):
        stats = benchmark_workload(pairs, length)
        print(stats)
