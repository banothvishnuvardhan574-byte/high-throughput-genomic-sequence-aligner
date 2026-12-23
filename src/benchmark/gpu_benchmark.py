"""Separate CPU, host-to-device, kernel, individual, and batch timings."""

from collections.abc import Iterable
from time import perf_counter

import numpy as np
from numba import cuda

from src.alignment.gpu_smith_waterman import (
    GPUWorkspace,
    smith_waterman_gpu_batch,
)
from src.alignment.scoring import ScoringConfig
from src.alignment.smith_waterman import build_scoring_matrix
from src.ingestion.validator import validate_dna_sequence


def _cpu_score(sequence_1: str, sequence_2: str, scoring: ScoringConfig) -> int:
    matrix = build_scoring_matrix(sequence_1, sequence_2, scoring)
    return max(max(row) for row in matrix)


def benchmark_gpu_alignment(
    sequence_1: str,
    sequence_2: str,
    *,
    iterations: int = 3,
    batch_pairs: Iterable[tuple[str, str]] | None = None,
) -> dict[str, float]:
    """Measure score-only CPU work, transfers, CUDA kernels, and batch calls."""
    if isinstance(iterations, bool) or not isinstance(iterations, int):
        raise TypeError("iterations must be an integer")
    if iterations <= 0:
        raise ValueError("iterations must be a positive integer")

    normalized_1 = validate_dna_sequence(
        sequence_1, allow_iupac=True, allow_empty=True
    )
    normalized_2 = validate_dna_sequence(
        sequence_2, allow_iupac=True, allow_empty=True
    )
    if not normalized_1 or not normalized_2:
        raise ValueError("Benchmark sequences must be non-empty")

    pairs = (
        list(batch_pairs)
        if batch_pairs is not None
        else [(sequence_1, sequence_2)]
    )
    if not pairs:
        raise ValueError("batch_pairs must contain at least one sequence pair")
    normalized_pairs = [
        (
            validate_dna_sequence(pair_1, allow_iupac=True, allow_empty=True),
            validate_dna_sequence(pair_2, allow_iupac=True, allow_empty=True),
        )
        for pair_1, pair_2 in pairs
    ]
    if any(not pair_1 or not pair_2 for pair_1, pair_2 in normalized_pairs):
        raise ValueError("Benchmark batch sequences must be non-empty")
    if not cuda.is_available():
        raise RuntimeError("Numba CUDA is unavailable; GPU benchmark cannot run")

    config = ScoringConfig()
    workspace = GPUWorkspace()
    gpu_score = workspace.score(normalized_1, normalized_2, config)
    cpu_score = _cpu_score(normalized_1, normalized_2, config)
    if gpu_score != cpu_score:
        raise RuntimeError(
            f"GPU score {gpu_score} does not match CPU score {cpu_score}"
        )

    batch_cpu_scores = [
        _cpu_score(pair[0], pair[1], config) for pair in normalized_pairs
    ]
    batch_gpu_scores = smith_waterman_gpu_batch(
        normalized_pairs, config, workspace=workspace
    )
    if batch_gpu_scores != batch_cpu_scores:
        raise RuntimeError("GPU batch scores do not match the CPU reference")

    encoded_1 = np.frombuffer(normalized_1.encode("ascii"), dtype=np.uint8)
    encoded_2 = np.frombuffer(normalized_2.encode("ascii"), dtype=np.uint8)
    cuda.synchronize()
    transfer_start = perf_counter()
    workspace._upload_encoded_sequences(
        normalized_1,
        normalized_2,
        encoded_1,
        encoded_2,
        force=True,
    )
    cuda.synchronize()
    transfer_seconds = perf_counter() - transfer_start

    kernel_times: list[float] = []
    for _ in range(iterations):
        cuda.synchronize()
        kernel_start = perf_counter()
        workspace._launch(len(normalized_1), len(normalized_2), config)
        cuda.synchronize()
        kernel_times.append(perf_counter() - kernel_start)

    cpu_times: list[float] = []
    individual_times: list[float] = []
    batch_times: list[float] = []
    for _ in range(iterations):
        cpu_start = perf_counter()
        _cpu_score(normalized_1, normalized_2, config)
        cpu_times.append(perf_counter() - cpu_start)

        individual_start = perf_counter()
        workspace.score(normalized_1, normalized_2, config)
        individual_times.append(perf_counter() - individual_start)

        batch_start = perf_counter()
        smith_waterman_gpu_batch(normalized_pairs, config, workspace=workspace)
        batch_times.append(perf_counter() - batch_start)

    return {
        "cpu_seconds": sum(cpu_times) / iterations,
        "gpu_transfer_seconds": transfer_seconds,
        "gpu_kernel_seconds": sum(kernel_times) / iterations,
        "gpu_individual_seconds": sum(individual_times) / iterations,
        "gpu_batch_seconds": sum(batch_times) / iterations,
    }
