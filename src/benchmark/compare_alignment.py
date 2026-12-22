"""Compare pure-Python Smith-Waterman against the accelerated alignment backend."""

from __future__ import annotations

import statistics
import time
import tracemalloc
from typing import Callable

from src.alignment.results import AlignmentResult
from src.alignment.smith_waterman import smith_waterman
from src.alignment.smith_waterman_fast import ACTIVE_BACKEND, smith_waterman_fast

AlignmentFunc = Callable[[str, str], AlignmentResult]


def generate_dna_sequence(length: int) -> str:
    """Build a deterministic synthetic DNA sequence of the requested length."""
    if isinstance(length, bool) or not isinstance(length, int) or length <= 0:
        raise ValueError("Sequence length must be a positive integer")
    motif = "ACGT"
    return (motif * ((length // len(motif)) + 1))[:length]


def _time_function(func: AlignmentFunc, seq_1: str, seq_2: str, iterations: int) -> float:
    """Return median elapsed milliseconds across repeated runs."""
    # Warm up once (ensures Numba JIT compile time is excluded when active).
    func(seq_1, seq_2)
    samples_ms: list[float] = []
    for _ in range(iterations):
        start = time.perf_counter()
        func(seq_1, seq_2)
        samples_ms.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(samples_ms)


def _peak_memory_mib(func: AlignmentFunc, seq_1: str, seq_2: str) -> float:
    """Measure peak Python-traced memory allocation in MiB for a single run."""
    if tracemalloc.is_tracing():
        raise RuntimeError("tracemalloc session is already active")
    tracemalloc.start()
    try:
        func(seq_1, seq_2)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak_bytes / (1024.0 * 1024.0)


def compare_backends(
    lengths: tuple[int, ...] = (100, 300, 500, 1000),
    iterations: int = 3,
) -> list[dict[str, float | int | str | bool]]:
    """Run timing, memory, and equivalence comparisons across sequence lengths."""
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations <= 0:
        raise ValueError("Iterations must be a positive integer")

    results: list[dict[str, float | int | str | bool]] = []
    for length in lengths:
        seq = generate_dna_sequence(length)
        ref_result = smith_waterman(seq, seq)
        fast_result = smith_waterman_fast(seq, seq)
        matches = ref_result == fast_result

        ref_ms = _time_function(smith_waterman, seq, seq, iterations)
        fast_ms = _time_function(smith_waterman_fast, seq, seq, iterations)
        ref_mib = _peak_memory_mib(smith_waterman, seq, seq)
        fast_mib = _peak_memory_mib(smith_waterman_fast, seq, seq)
        speedup = ref_ms / fast_ms if fast_ms > 0 else 0.0

        results.append(
            {
                "length_bp": length,
                "backend": ACTIVE_BACKEND,
                "ref_ms": round(ref_ms, 2),
                "fast_ms": round(fast_ms, 2),
                "speedup_x": round(speedup, 2),
                "ref_peak_mib": round(ref_mib, 3),
                "fast_peak_mib": round(fast_mib, 3),
                "exact_match": matches,
            }
        )
    return results


def main() -> None:
    print(f"Active accelerated backend: {ACTIVE_BACKEND}")
    rows = compare_backends()
    print(
        f"{'Length (bp)':>12} | {'Ref (ms)':>10} | {'Fast (ms)':>10} | "
        f"{'Speedup':>8} | {'Ref (MiB)':>10} | {'Fast (MiB)':>10} | {'Match':>6}"
    )
    print("-" * 82)
    for row in rows:
        print(
            f"{row['length_bp']:>12} | {row['ref_ms']:>10.2f} | {row['fast_ms']:>10.2f} | "
            f"{row['speedup_x']:>7.2f}x | {row['ref_peak_mib']:>10.3f} | "
            f"{row['fast_peak_mib']:>10.3f} | {str(row['exact_match']):>6}"
        )


if __name__ == "__main__":
    main()
