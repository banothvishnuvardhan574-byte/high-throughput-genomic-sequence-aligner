"""Execution-time benchmarks for DNA sequence alignment."""

from collections.abc import Callable
from time import perf_counter


def benchmark_alignment(
    align_function: Callable[[str, str], object],
    sequence_1: str,
    sequence_2: str,
    iterations: int = 5,
) -> dict[str, float]:
    """Measure repeated alignment calls and return elapsed-time statistics."""
    if isinstance(iterations, bool) or not isinstance(iterations, int):
        raise TypeError("iterations must be an integer")
    if iterations <= 0:
        raise ValueError("iterations must be a positive integer")

    elapsed_times: list[float] = []
    for _ in range(iterations):
        start = perf_counter()
        align_function(sequence_1, sequence_2)
        elapsed_times.append(perf_counter() - start)

    return {
        "average_seconds": sum(elapsed_times) / iterations,
        "minimum_seconds": min(elapsed_times),
        "maximum_seconds": max(elapsed_times),
    }


def main() -> None:
    """Print timing and memory baselines for representative sequence sizes."""
    from src.alignment import smith_waterman
    from src.benchmark.memory_profiler import measure_memory

    print("Length (bp)  Average (s)  Minimum (s)  Maximum (s)  Peak memory (MiB)")
    for length in (100, 500, 1000, 2000):
        sequence = ("ACGT" * ((length + 3) // 4))[:length]
        timing = benchmark_alignment(smith_waterman, sequence, sequence, iterations=3)
        memory = measure_memory(smith_waterman, sequence, sequence)
        print(
            f"{length:>11}  {timing['average_seconds']:>11.6f}  "
            f"{timing['minimum_seconds']:>11.6f}  "
            f"{timing['maximum_seconds']:>11.6f}  "
            f"{memory['peak_memory_mb']:>16.3f}"
        )


if __name__ == "__main__":
    main()
