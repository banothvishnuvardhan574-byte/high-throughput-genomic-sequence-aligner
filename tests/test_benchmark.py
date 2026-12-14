"""Tests for alignment timing and memory measurement helpers."""

import tracemalloc

import pytest

from src.benchmark.benchmark import benchmark_alignment
from src.benchmark.memory_profiler import measure_memory


def _sample_alignment(sequence_1: str, sequence_2: str) -> int:
    return len(sequence_1) + len(sequence_2)


def test_benchmark_alignment_returns_elapsed_time_statistics() -> None:
    calls: list[tuple[str, str]] = []

    def align(sequence_1: str, sequence_2: str) -> None:
        calls.append((sequence_1, sequence_2))

    result = benchmark_alignment(align, "ACGT", "ACGT", iterations=3)

    assert len(calls) == 3
    assert result["minimum_seconds"] >= 0
    assert result["minimum_seconds"] <= result["average_seconds"]
    assert result["average_seconds"] <= result["maximum_seconds"]


@pytest.mark.parametrize("iterations", [0, -1])
def test_benchmark_alignment_rejects_nonpositive_iterations(
    iterations: int,
) -> None:
    with pytest.raises(ValueError, match="positive"):
        benchmark_alignment(_sample_alignment, "A", "A", iterations)


@pytest.mark.parametrize("iterations", [True, 1.5])
def test_benchmark_alignment_rejects_non_integer_iterations(
    iterations: int | float | bool,
) -> None:
    with pytest.raises(TypeError, match="integer"):
        benchmark_alignment(
            _sample_alignment,
            "AC",
            "AC",
            iterations,  # type: ignore[arg-type]
        )


def test_benchmark_alignment_handles_different_sequence_lengths() -> None:
    short_result = benchmark_alignment(
        _sample_alignment,
        "ACGT",
        "ACGT",
        iterations=2,
    )
    long_result = benchmark_alignment(
        _sample_alignment,
        "ACGT" * 25,
        "ACGT" * 25,
        iterations=2,
    )

    assert short_result["average_seconds"] >= 0
    assert long_result["average_seconds"] >= 0


def test_measure_memory_returns_nonnegative_mib_measurements() -> None:
    result = measure_memory(lambda size: bytearray(size), 4096)

    assert result["current_memory_mb"] >= 0
    assert result["peak_memory_mb"] > 0
    assert result["peak_memory_mb"] >= result["current_memory_mb"]


def test_measure_memory_stops_tracing_when_function_raises() -> None:
    def fail() -> None:
        raise RuntimeError("measurement failed")

    with pytest.raises(RuntimeError, match="measurement failed"):
        measure_memory(fail)

    assert not tracemalloc.is_tracing()


def test_measure_memory_rejects_an_existing_trace_session() -> None:
    tracemalloc.start()
    try:
        with pytest.raises(RuntimeError, match="already tracing"):
            measure_memory(lambda: None)
    finally:
        tracemalloc.stop()
