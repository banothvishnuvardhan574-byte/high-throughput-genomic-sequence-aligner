"""Numba CUDA-accelerated Smith-Waterman local sequence alignment."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from genomic_aligner.alignment.smith_waterman import (
    AlignmentResult,
    ScoringConfig,
    _normalize_sequence,
    build_scoring_matrix,
    smith_waterman,
    traceback_alignment,
)
from genomic_aligner.cuda.device import is_cuda_available, require_cuda
from genomic_aligner.cuda.memory import CUDABufferPool

BackendType = Literal["auto", "cpu", "gpu"]

_KERNEL_CACHE: Any = None


def _get_sw_kernel() -> Any:
    """Compile and cache the Numba CUDA Smith-Waterman kernel."""
    global _KERNEL_CACHE
    if _KERNEL_CACHE is not None:
        return _KERNEL_CACHE

    require_cuda()
    from numba import cuda

    @cuda.jit
    def _sw_batch_kernel(
        queries_flat: Any,
        query_offsets: Any,
        query_lengths: Any,
        reference: Any,
        ref_len: int,
        match_score: int,
        mismatch_score: int,
        gap_score: int,
        dp_prev_all: Any,
        dp_curr_all: Any,
        out_scores: Any,
        out_end1: Any,
        out_end2: Any,
    ) -> None:
        idx = cuda.grid(1)
        if idx >= query_lengths.shape[0]:
            return

        q_offset = query_offsets[idx]
        q_len = query_lengths[idx]
        if q_len == 0 or ref_len == 0:
            out_scores[idx] = 0
            out_end1[idx] = 0
            out_end2[idx] = 0
            return

        stride = ref_len + 1
        base = idx * stride

        for j in range(stride):
            dp_prev_all[base + j] = 0
            dp_curr_all[base + j] = 0

        best_score = 0
        best_i = 0
        best_j = 0

        for i in range(1, q_len + 1):
            b1 = queries_flat[q_offset + i - 1]
            dp_curr_all[base] = 0
            for j in range(1, ref_len + 1):
                sub = match_score if b1 == reference[j - 1] else mismatch_score
                diag = dp_prev_all[base + j - 1] + sub
                up = dp_prev_all[base + j] + gap_score
                left = dp_curr_all[base + j - 1] + gap_score

                val = 0
                if diag > val:
                    val = diag
                if up > val:
                    val = up
                if left > val:
                    val = left

                dp_curr_all[base + j] = val
                if val > best_score:
                    best_score = val
                    best_i = i
                    best_j = j

            for j in range(stride):
                dp_prev_all[base + j] = dp_curr_all[base + j]

        out_scores[idx] = best_score
        out_end1[idx] = best_i
        out_end2[idx] = best_j

    _KERNEL_CACHE = _sw_batch_kernel
    return _KERNEL_CACHE


def smith_waterman_batch_cuda(
    queries: Sequence[str],
    reference: str,
    match: int = 2,
    mismatch: int = -1,
    gap: int = -2,
    pool: CUDABufferPool | None = None,
    stream: Any | None = None,
    timings: dict[str, float] | None = None,
) -> list[AlignmentResult]:
    """Run batch Smith-Waterman alignment on CUDA GPU.

    Each thread computes one independent (query, reference) alignment using
    row-by-row dynamic programming, then converts results into AlignmentResult.
    When a stream is supplied, host transfers and kernel execution are queued
    on that stream and synchronized before the results are returned.
    """
    require_cuda()
    cfg = ScoringConfig(match=match, mismatch=mismatch, gap=gap)
    norm_ref = _normalize_sequence(reference, "seq2")
    norm_queries = [_normalize_sequence(q, "seq1") for q in queries]

    if not norm_queries:
        return []

    import numpy as np
    from numba import cuda

    num_queries = len(norm_queries)
    ref_len = len(norm_ref)

    offsets = np.zeros(num_queries, dtype=np.int32)
    lengths = np.zeros(num_queries, dtype=np.int32)
    total_q_bytes = 0
    for idx, q in enumerate(norm_queries):
        offsets[idx] = total_q_bytes
        lengths[idx] = len(q)
        total_q_bytes += len(q)

    queries_bytes = np.frombuffer(
        "".join(norm_queries).encode("ascii"), dtype=np.uint8
    ) if total_q_bytes > 0 else np.zeros(1, dtype=np.uint8)
    ref_bytes = np.frombuffer(
        norm_ref.encode("ascii"), dtype=np.uint8
    ) if ref_len > 0 else np.zeros(1, dtype=np.uint8)

    local_pool = pool if pool is not None else CUDABufferPool(stream=stream)
    owns_pool = pool is None
    try:
        d_queries = local_pool.ensure_array("queries", (queries_bytes.size,), np.uint8)
        d_offsets = local_pool.ensure_array("offsets", (num_queries,), np.int32)
        d_lengths = local_pool.ensure_array("lengths", (num_queries,), np.int32)
        d_ref = local_pool.ensure_array("ref", (ref_bytes.size,), np.uint8)
        d_dp_prev = local_pool.ensure_array("dp_prev", (num_queries * (ref_len + 1),), np.int32)
        d_dp_curr = local_pool.ensure_array("dp_curr", (num_queries * (ref_len + 1),), np.int32)
        d_scores = local_pool.ensure_array("scores", (num_queries,), np.int32)
        d_end1 = local_pool.ensure_array("end1", (num_queries,), np.int32)
        d_end2 = local_pool.ensure_array("end2", (num_queries,), np.int32)

        if stream is None:
            d_queries[: queries_bytes.size].copy_to_device(queries_bytes)
            d_offsets[:num_queries].copy_to_device(offsets)
            d_lengths[:num_queries].copy_to_device(lengths)
            d_ref[: ref_bytes.size].copy_to_device(ref_bytes)
        else:
            pinned_queries = cuda.pinned_array(queries_bytes.shape, dtype=np.uint8)
            pinned_offsets = cuda.pinned_array(offsets.shape, dtype=np.int32)
            pinned_lengths = cuda.pinned_array(lengths.shape, dtype=np.int32)
            pinned_ref = cuda.pinned_array(ref_bytes.shape, dtype=np.uint8)
            pinned_queries[:] = queries_bytes
            pinned_offsets[:] = offsets
            pinned_lengths[:] = lengths
            pinned_ref[:] = ref_bytes
            transfer_start = cuda.event()
            transfer_end = cuda.event()
            transfer_start.record(stream)
            d_queries[: queries_bytes.size].copy_to_device(
                pinned_queries, stream=stream
            )
            d_offsets[:num_queries].copy_to_device(pinned_offsets, stream=stream)
            d_lengths[:num_queries].copy_to_device(pinned_lengths, stream=stream)
            d_ref[: ref_bytes.size].copy_to_device(pinned_ref, stream=stream)
            transfer_end.record(stream)

        kernel = _get_sw_kernel()
        threads_per_block = 128
        blocks = (num_queries + threads_per_block - 1) // threads_per_block
        kernel_start = (
            cuda.event() if timings is not None and stream is not None else None
        )
        kernel_end = (
            cuda.event() if timings is not None and stream is not None else None
        )
        if stream is None:
            kernel[blocks, threads_per_block](
                d_queries,
                d_offsets,
                d_lengths,
                d_ref,
                ref_len,
                cfg.match,
                cfg.mismatch,
                cfg.gap,
                d_dp_prev,
                d_dp_curr,
                d_scores,
                d_end1,
                d_end2,
            )
            cuda.synchronize()
            h_scores = d_scores[:num_queries].copy_to_host()
            h_end1 = d_end1[:num_queries].copy_to_host()
            h_end2 = d_end2[:num_queries].copy_to_host()
        else:
            if kernel_start is not None:
                kernel_start.record(stream)
            kernel[blocks, threads_per_block, stream](
                d_queries,
                d_offsets,
                d_lengths,
                d_ref,
                ref_len,
                cfg.match,
                cfg.mismatch,
                cfg.gap,
                d_dp_prev,
                d_dp_curr,
                d_scores,
                d_end1,
                d_end2,
            )
            if kernel_end is not None:
                kernel_end.record(stream)
            pinned_scores = cuda.pinned_array((num_queries,), dtype=np.int32)
            pinned_end1 = cuda.pinned_array((num_queries,), dtype=np.int32)
            pinned_end2 = cuda.pinned_array((num_queries,), dtype=np.int32)
            download_start = cuda.event() if timings is not None else None
            download_end = cuda.event() if timings is not None else None
            if download_start is not None:
                download_start.record(stream)
            d_scores[:num_queries].copy_to_host(pinned_scores, stream=stream)
            d_end1[:num_queries].copy_to_host(pinned_end1, stream=stream)
            d_end2[:num_queries].copy_to_host(pinned_end2, stream=stream)
            if download_end is not None:
                download_end.record(stream)
            stream.synchronize()
            h_scores = pinned_scores
            h_end1 = pinned_end1
            h_end2 = pinned_end2
            if timings is not None:
                timings["gpu_transfer_seconds"] = (
                    cuda.event_elapsed_time(transfer_start, transfer_end) / 1000.0
                    + cuda.event_elapsed_time(download_start, download_end) / 1000.0
                )
                if kernel_start is not None and kernel_end is not None:
                    timings["gpu_kernel_seconds"] = (
                        cuda.event_elapsed_time(kernel_start, kernel_end) / 1000.0
                    )

    finally:
        if owns_pool:
            local_pool.release()

    results: list[AlignmentResult] = []
    for idx, q in enumerate(norm_queries):
        score = int(h_scores[idx])
        if score == 0:
            results.append(AlignmentResult("", "", 0, 0, 0, 0, 0))
            continue

        end1 = int(h_end1[idx])
        end2 = int(h_end2[idx])
        sub_q = q[:end1]
        sub_r = norm_ref[:end2]
        matrix = build_scoring_matrix(sub_q, sub_r, cfg)
        results.append(traceback_alignment(sub_q, sub_r, matrix, cfg))

    return results


def smith_waterman_cuda(
    seq1: str,
    seq2: str,
    match: int = 2,
    mismatch: int = -1,
    gap: int = -2,
    pool: CUDABufferPool | None = None,
) -> AlignmentResult:
    """Align a single pair of sequences using CUDA."""
    return smith_waterman_batch_cuda(
        [seq1],
        seq2,
        match=match,
        mismatch=mismatch,
        gap=gap,
        pool=pool,
    )[0]


def align_with_backend(
    seq1: str,
    seq2: str,
    *,
    backend: BackendType = "auto",
    match: int = 2,
    mismatch: int = -1,
    gap: int = -2,
    pool: CUDABufferPool | None = None,
) -> AlignmentResult:
    """Align two sequences using 'auto' (GPU if available else CPU), 'cpu', or 'gpu'."""
    if backend not in {"auto", "cpu", "gpu"}:
        raise ValueError(f"Unsupported backend: {backend!r}. Expected 'auto', 'cpu', or 'gpu'.")

    if backend == "cpu":
        return smith_waterman(seq1, seq2, match=match, mismatch=mismatch, gap=gap)
    if backend == "gpu":
        return smith_waterman_cuda(seq1, seq2, match=match, mismatch=mismatch, gap=gap, pool=pool)

    if is_cuda_available():
        return smith_waterman_cuda(seq1, seq2, match=match, mismatch=mismatch, gap=gap, pool=pool)
    return smith_waterman(seq1, seq2, match=match, mismatch=mismatch, gap=gap)


def align_batch_with_backend(
    queries: Sequence[str],
    reference: str,
    *,
    backend: BackendType = "auto",
    match: int = 2,
    mismatch: int = -1,
    gap: int = -2,
    pool: CUDABufferPool | None = None,
) -> tuple[list[AlignmentResult], Literal["cpu", "gpu"]]:
    """Align a batch of queries against a reference, returning (results, actual_backend)."""
    if backend not in {"auto", "cpu", "gpu"}:
        raise ValueError(f"Unsupported backend: {backend!r}. Expected 'auto', 'cpu', or 'gpu'.")

    use_gpu = backend == "gpu" or (backend == "auto" and is_cuda_available())
    if use_gpu:
        return (
            smith_waterman_batch_cuda(
                queries,
                reference,
                match=match,
                mismatch=mismatch,
                gap=gap,
                pool=pool,
            ),
            "gpu",
        )

    return (
        [smith_waterman(q, reference, match=match, mismatch=mismatch, gap=gap) for q in queries],
        "cpu",
    )
