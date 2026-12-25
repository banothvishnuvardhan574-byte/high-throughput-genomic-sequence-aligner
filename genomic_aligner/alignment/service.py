"""High-level CPU alignment service integrating ingestion and Smith-Waterman."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path
from time import perf_counter
from typing import Any

from numba import cuda

from genomic_aligner.alignment.smith_waterman import (
    AlignmentResult,
    ScoringConfig,
    smith_waterman,
)
from genomic_aligner.cuda.device import is_cuda_available, require_cuda
from genomic_aligner.cuda.memory import CUDABufferPool
from genomic_aligner.cuda.smith_waterman_cuda import (
    BackendType,
    align_batch_with_backend,
    smith_waterman_batch_cuda,
)
from genomic_aligner.ingestion.chunk_reader import DEFAULT_CHUNK_SIZE
from genomic_aligner.ingestion.fasta_parser import IngestionMethod
from genomic_aligner.ingestion.pipeline import ingest_sequences
from genomic_aligner.ingestion.record import SequenceRecord
from genomic_aligner.ingestion.validator import validate_sequence

_SEQUENCE_FILE_SUFFIXES = {".fasta", ".fa", ".fna", ".fastq", ".fq"}


def _read_record_batch(
    records: Iterator[SequenceRecord], batch_size: int
) -> tuple[list[SequenceRecord], float]:
    started = perf_counter()
    batch = list(islice(records, batch_size))
    return batch, perf_counter() - started


@dataclass(frozen=True)
class StructuredAlignmentResult:
    """Structured alignment output for downstream CPU, CUDA, and dashboard consumers."""

    record_id: str
    description: str
    query_length: int
    reference_length: int
    score: int
    aligned_query: str
    aligned_reference: str
    query_start: int
    query_end: int
    reference_start: int
    reference_end: int
    matches: int
    aligned_length: int
    identity: float

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)


def _build_structured_result(
    record: SequenceRecord,
    ref_len: int,
    result: AlignmentResult,
) -> StructuredAlignmentResult:
    aligned_len = len(result.aligned_seq1)
    matches = sum(
        1
        for a, b in zip(result.aligned_seq1, result.aligned_seq2)
        if a == b and a != "-"
    )
    identity = (matches / aligned_len) if aligned_len > 0 else 0.0
    return StructuredAlignmentResult(
        record_id=record.id,
        description=record.description,
        query_length=len(record.sequence),
        reference_length=ref_len,
        score=result.score,
        aligned_query=result.aligned_seq1,
        aligned_reference=result.aligned_seq2,
        query_start=result.start1,
        query_end=result.end1,
        reference_start=result.start2,
        reference_end=result.end2,
        matches=matches,
        aligned_length=aligned_len,
        identity=identity,
    )


def load_reference_sequence(reference: str | Path) -> tuple[str, str]:
    """Load and validate a single reference sequence from a file path or raw string."""
    if isinstance(reference, Path):
        if not reference.exists():
            raise FileNotFoundError(f"Reference file not found: {reference}")
        return _read_single_reference_file(reference)

    if not isinstance(reference, str):
        raise TypeError(f"reference must be str or Path, got {type(reference).__name__}")

    candidate = Path(reference)
    if candidate.exists() and candidate.is_file():
        return _read_single_reference_file(candidate)

    if candidate.suffix.lower() in _SEQUENCE_FILE_SUFFIXES or "/" in reference or "\\" in reference:
        raise FileNotFoundError(f"Reference file not found: {reference}")

    validated = validate_sequence(reference, allow_empty=False)
    return "reference", validated


def _read_single_reference_file(path: Path) -> tuple[str, str]:
    records = ingest_sequences(path, method="streaming", allow_empty_sequence=False)
    first = next(records, None)
    if first is None:
        raise ValueError(f"Reference file contains no sequence records: {path}")
    if next(records, None) is not None:
        raise ValueError(f"Reference file must contain exactly one sequence record: {path}")
    return first.id, first.sequence


class AlignmentService:
    """Stateless-friendly service coordinating incremental ingestion and alignment."""

    def __init__(
        self,
        *,
        scoring: ScoringConfig | None = None,
        method: IngestionMethod = "chunked",
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        allow_empty_sequence: bool = False,
        backend: BackendType = "auto",
        batch_size: int = 128,
    ) -> None:
        if backend not in {"auto", "cpu", "gpu"}:
            raise ValueError(f"Unsupported backend: {backend!r}")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.scoring = scoring if scoring is not None else ScoringConfig()
        self.method = method
        self.chunk_size = chunk_size
        self.allow_empty_sequence = allow_empty_sequence
        self.backend = backend
        self.batch_size = batch_size

    def iter_align(
        self,
        input_path: str | Path,
        reference: str | Path,
        *,
        file_format: str | None = None,
        on_progress: Callable[[int, StructuredAlignmentResult], None] | None = None,
    ) -> Iterator[StructuredAlignmentResult]:
        """Stream records from input_path and yield StructuredAlignmentResult incrementally."""
        _, ref_seq = load_reference_sequence(reference)
        ref_len = len(ref_seq)
        records = ingest_sequences(
            input_path,
            method=self.method,
            chunk_size=self.chunk_size,
            allow_empty_sequence=self.allow_empty_sequence,
            file_format=file_format,
        )
        use_gpu = self.backend == "gpu" or (self.backend == "auto" and is_cuda_available())
        if not use_gpu:
            for index, record in enumerate(records, start=1):
                raw_result = smith_waterman(
                    record.sequence,
                    ref_seq,
                    match=self.scoring.match,
                    mismatch=self.scoring.mismatch,
                    gap=self.scoring.gap,
                )
                structured = _build_structured_result(record, ref_len, raw_result)
                if on_progress is not None:
                    on_progress(index, structured)
                yield structured
            return

        index = 0
        batch: list[SequenceRecord] = []
        with CUDABufferPool() as pool:
            for record in records:
                batch.append(record)
                if len(batch) >= self.batch_size:
                    raw_results, _ = align_batch_with_backend(
                        [r.sequence for r in batch],
                        ref_seq,
                        backend="gpu",
                        match=self.scoring.match,
                        mismatch=self.scoring.mismatch,
                        gap=self.scoring.gap,
                        pool=pool,
                    )
                    for rec, raw_res in zip(batch, raw_results):
                        index += 1
                        structured = _build_structured_result(rec, ref_len, raw_res)
                        if on_progress is not None:
                            on_progress(index, structured)
                        yield structured
                    batch.clear()

            if batch:
                raw_results, _ = align_batch_with_backend(
                    [r.sequence for r in batch],
                    ref_seq,
                    backend="gpu",
                    match=self.scoring.match,
                    mismatch=self.scoring.mismatch,
                    gap=self.scoring.gap,
                    pool=pool,
                )
                for rec, raw_res in zip(batch, raw_results):
                    index += 1
                    structured = _build_structured_result(rec, ref_len, raw_res)
                    if on_progress is not None:
                        on_progress(index, structured)
                    yield structured

    def align_file(
        self,
        input_path: str | Path,
        reference: str | Path,
        *,
        file_format: str | None = None,
        on_progress: Callable[[int, StructuredAlignmentResult], None] | None = None,
    ) -> list[StructuredAlignmentResult]:
        """Run the full alignment pipeline and return all structured results."""
        return list(
            self.iter_align(
                input_path,
                reference,
                file_format=file_format,
                on_progress=on_progress,
            )
        )

    def iter_align_concurrent(
        self,
        input_path: str | Path,
        reference: str | Path,
        *,
        file_format: str | None = None,
        on_progress: Callable[[int, StructuredAlignmentResult], None] | None = None,
        timings: dict[str, float] | None = None,
    ) -> Iterator[StructuredAlignmentResult]:
        """Prefetch input batches while a dedicated CUDA stream aligns the prior batch."""
        if self.backend == "cpu":
            raise ValueError("Concurrent GPU alignment requires backend='gpu' or 'auto'")
        require_cuda()
        _, ref_seq = load_reference_sequence(reference)
        records = iter(
            ingest_sequences(
                input_path,
                method=self.method,
                chunk_size=self.chunk_size,
                allow_empty_sequence=self.allow_empty_sequence,
                file_format=file_format,
            )
        )
        stream = cuda.stream()
        index = 0
        if timings is not None:
            timings.clear()
            timings.update(
                {
                    "cpu_preparation_seconds": 0.0,
                    "gpu_transfer_seconds": 0.0,
                    "gpu_kernel_seconds": 0.0,
                }
            )

        with CUDABufferPool(stream=stream) as pool:
            with ThreadPoolExecutor(max_workers=1) as reader:
                pending_batch = reader.submit(
                    _read_record_batch, records, self.batch_size
                )
                while True:
                    batch, preparation_seconds = pending_batch.result()
                    if timings is not None:
                        timings["cpu_preparation_seconds"] += preparation_seconds
                    if not batch:
                        break
                    pending_batch = reader.submit(
                        _read_record_batch, records, self.batch_size
                    )

                    batch_timings = {} if timings is not None else None
                    raw_results = smith_waterman_batch_cuda(
                        [record.sequence for record in batch],
                        ref_seq,
                        match=self.scoring.match,
                        mismatch=self.scoring.mismatch,
                        gap=self.scoring.gap,
                        pool=pool,
                        stream=stream,
                        timings=batch_timings,
                    )
                    if timings is not None and batch_timings is not None:
                        for key in ("gpu_transfer_seconds", "gpu_kernel_seconds"):
                            timings[key] += batch_timings.get(key, 0.0)
                    if len(raw_results) != len(batch):
                        raise RuntimeError(
                            "CUDA aligner returned a different number of "
                            "results than input records"
                        )

                    for record, raw_result in zip(batch, raw_results):
                        index += 1
                        structured = _build_structured_result(
                            record, len(ref_seq), raw_result
                        )
                        if on_progress is not None:
                            on_progress(index, structured)
                        yield structured

    def align_file_concurrent(
        self,
        input_path: str | Path,
        reference: str | Path,
        *,
        file_format: str | None = None,
        on_progress: Callable[[int, StructuredAlignmentResult], None] | None = None,
        timings: dict[str, float] | None = None,
    ) -> list[StructuredAlignmentResult]:
        """Run the concurrent CUDA pipeline and collect all alignment results."""
        return list(
            self.iter_align_concurrent(
                input_path,
                reference,
                file_format=file_format,
                on_progress=on_progress,
                timings=timings,
            )
        )
