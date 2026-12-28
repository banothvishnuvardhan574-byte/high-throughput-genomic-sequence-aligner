"""Unified CPU/GPU orchestration pipeline for high-throughput sequence alignment."""

from __future__ import annotations

import concurrent.futures
import time
import tracemalloc
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from genomic_aligner.dashboard.monitor import PipelineDashboard

from genomic_aligner.alignment.service import (
    StructuredAlignmentResult,
    _build_structured_result,
    load_reference_sequence,
)
from genomic_aligner.alignment.smith_waterman import AlignmentResult, smith_waterman
from genomic_aligner.cuda.device import CUDANotAvailableError, is_cuda_available
from genomic_aligner.cuda.memory import CUDABufferPool
from genomic_aligner.cuda.smith_waterman_cuda import align_batch_with_backend
from genomic_aligner.indexing import CandidateFilter, FMIndex
from genomic_aligner.ingestion.record import SequenceRecord
from genomic_aligner.orchestration.config import OrchestrationConfig, OrchestrationMetrics
from genomic_aligner.orchestration.prefetcher import AsyncBatchPrefetcher


def _align_single_cpu(
    seq: str,
    ref_seq: str,
    match: int,
    mismatch: int,
    gap: int,
) -> AlignmentResult:
    return smith_waterman(seq, ref_seq, match=match, mismatch=mismatch, gap=gap)


def _align_single_indexed(
    seq: str,
    ref_seq: str,
    cand_filter: CandidateFilter,
    match: int,
    mismatch: int,
    gap: int,
) -> AlignmentResult:
    candidates = cand_filter.find_candidates(seq)
    if not candidates:
        return AlignmentResult("", "", 0, 0, 0, 0, 0)

    best: AlignmentResult | None = None
    for cand in candidates:
        sub_ref = ref_seq[cand.start : cand.end]
        res = smith_waterman(seq, sub_ref, match=match, mismatch=mismatch, gap=gap)
        shifted = AlignmentResult(
            aligned_seq1=res.aligned_seq1,
            aligned_seq2=res.aligned_seq2,
            score=res.score,
            start1=res.start1,
            end1=res.end1,
            start2=res.start2 + cand.start if res.score > 0 else 0,
            end2=res.end2 + cand.start if res.score > 0 else 0,
        )
        if best is None or shifted.score > best.score:
            best = shifted
    return best if best is not None else AlignmentResult("", "", 0, 0, 0, 0, 0)


class OrchestratedAligner:
    """Coordinates async I/O prefetching, concurrent CPU workers, and GPU batch alignment."""

    def __init__(self, config: OrchestrationConfig | None = None) -> None:
        self.config = config if config is not None else OrchestrationConfig()

    def _align_batch_cpu_concurrent(
        self,
        executor: concurrent.futures.ThreadPoolExecutor,
        batch: list[SequenceRecord],
        ref_seq: str,
    ) -> list[AlignmentResult]:
        cfg = self.config.scoring
        futures = [
            executor.submit(
                _align_single_cpu,
                rec.sequence,
                ref_seq,
                cfg.match,
                cfg.mismatch,
                cfg.gap,
            )
            for rec in batch
        ]
        # Collect in submission order to preserve deterministic output ordering.
        return [fut.result() for fut in futures]

    def iter_align(
        self,
        input_path: str | Path,
        reference: str | Path,
        *,
        file_format: str | None = None,
        on_progress: Callable[[int, StructuredAlignmentResult], None] | None = None,
        dashboard: PipelineDashboard | None = None,
    ) -> Iterator[StructuredAlignmentResult]:
        """Stream-align records using async prefetching and CPU/GPU coordination."""
        for structured, _ in self._iter_align_with_stats(
            input_path,
            reference,
            file_format=file_format,
            on_progress=on_progress,
            dashboard=dashboard,
        ):
            yield structured

    def align_file(
        self,
        input_path: str | Path,
        reference: str | Path,
        *,
        file_format: str | None = None,
        on_progress: Callable[[int, StructuredAlignmentResult], None] | None = None,
        dashboard: PipelineDashboard | None = None,
    ) -> tuple[list[StructuredAlignmentResult], OrchestrationMetrics]:
        """Run the full orchestrated pipeline and return results plus execution metrics."""
        self._last_metrics: OrchestrationMetrics | None = None
        results = list(
            self.iter_align(
                input_path,
                reference,
                file_format=file_format,
                on_progress=on_progress,
                dashboard=dashboard,
            )
        )
        assert self._last_metrics is not None
        return results, self._last_metrics

    def _iter_align_with_stats(
        self,
        input_path: str | Path,
        reference: str | Path,
        *,
        file_format: str | None = None,
        on_progress: Callable[[int, StructuredAlignmentResult], None] | None = None,
        dashboard: PipelineDashboard | None = None,
    ) -> Iterator[tuple[StructuredAlignmentResult, OrchestrationMetrics | None]]:
        _, ref_seq = load_reference_sequence(reference)
        ref_len = len(ref_seq)
        cand_filter = None
        if self.config.use_index:
            if dashboard is not None:
                dashboard.state.set_stage("Indexing")
                dashboard.refresh()
            idx_t0 = time.perf_counter()
            cand_filter = CandidateFilter(FMIndex(ref_seq), self.config.candidate_filter_config)
            if dashboard is not None:
                dashboard.state.index_build_seconds = time.perf_counter() - idx_t0
                dashboard.state.add_event(
                    f"Built FM-Index in {dashboard.state.index_build_seconds:.4f}s"
                )

        use_gpu = self.config.backend == "gpu" or (
            self.config.backend == "auto" and is_cuda_available()
        )
        if self.config.backend == "gpu" and not is_cuda_available():
            raise CUDANotAvailableError("GPU backend requested but CUDA is unavailable.")

        if self.config.track_memory:
            tracemalloc.start()

        start_time = time.perf_counter()
        batch_times: list[float] = []
        total_records = 0
        total_batches = 0
        fallback_count = 0
        used_gpu_successfully = False

        prefetcher = AsyncBatchPrefetcher(
            input_path,
            batch_size=self.config.batch_size,
            prefetch_batches=self.config.prefetch_batches,
            method=self.config.method,
            chunk_size=self.config.chunk_size,
            allow_empty_sequence=self.config.allow_empty_sequence,
            file_format=file_format,
        )

        pool = CUDABufferPool() if use_gpu else None
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=self.config.cpu_workers)

        try:
            if dashboard is not None:
                dashboard.state.set_stage("Aligning")
                dashboard.refresh()
            with prefetcher:
                for batch in prefetcher:
                    batch_start = time.perf_counter()
                    total_batches += 1
                    batch_used_gpu = False
                    batch_fallback = False

                    raw_results: list[AlignmentResult]
                    if cand_filter is not None:
                        cfg = self.config.scoring
                        futures = [
                            executor.submit(
                                _align_single_indexed,
                                rec.sequence,
                                ref_seq,
                                cand_filter,
                                cfg.match,
                                cfg.mismatch,
                                cfg.gap,
                            )
                            for rec in batch
                        ]
                        raw_results = [fut.result() for fut in futures]
                        if dashboard is not None:
                            dashboard.state.sw_calls_executed += len(batch)
                    elif use_gpu and pool is not None:
                        try:
                            raw_results, _ = align_batch_with_backend(
                                [r.sequence for r in batch],
                                ref_seq,
                                backend="gpu",
                                match=self.config.scoring.match,
                                mismatch=self.config.scoring.mismatch,
                                gap=self.config.scoring.gap,
                                pool=pool,
                            )
                            used_gpu_successfully = True
                            batch_used_gpu = True
                        except Exception:
                            if self.config.backend == "gpu":
                                raise
                            fallback_count += 1
                            batch_fallback = True
                            raw_results = self._align_batch_cpu_concurrent(executor, batch, ref_seq)
                    else:
                        raw_results = self._align_batch_cpu_concurrent(executor, batch, ref_seq)

                    batch_elapsed = time.perf_counter() - batch_start
                    batch_times.append(batch_elapsed)
                    if dashboard is not None:
                        dashboard.state.record_batch(
                            batch_records=len(batch),
                            batch_seconds=batch_elapsed,
                            used_gpu=batch_used_gpu,
                            fallback=batch_fallback,
                        )
                        dashboard.refresh()

                    for rec, raw_res in zip(batch, raw_results):
                        total_records += 1
                        structured = _build_structured_result(rec, ref_len, raw_res)
                        if on_progress is not None:
                            on_progress(total_records, structured)
                        yield structured, None
        finally:
            prefetcher.close()
            executor.shutdown(wait=True, cancel_futures=True)
            if pool is not None:
                pool.release()
            if self.config.track_memory:
                _, peak_bytes = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                peak_kib: float | None = peak_bytes / 1024.0
            else:
                peak_kib = None

        elapsed = time.perf_counter() - start_time
        if used_gpu_successfully and fallback_count > 0:
            backend_used = "gpu+cpu_fallback"
        elif used_gpu_successfully:
            backend_used = "gpu"
        else:
            backend_used = "cpu"

        metrics = OrchestrationMetrics(
            total_records=total_records,
            total_batches=total_batches,
            backend_used=backend_used,
            elapsed_seconds=elapsed,
            records_per_second=(total_records / elapsed) if elapsed > 0 else 0.0,
            batch_times_seconds=tuple(batch_times),
            avg_batch_seconds=(sum(batch_times) / len(batch_times)) if batch_times else 0.0,
            peak_memory_kib=peak_kib,
            fallback_count=fallback_count,
        )
        # Emit final metrics on a sentinel-free second pass? No: align_file collects
        # metrics if we store it on the instance, or we can store last_metrics.
        self._last_metrics = metrics
