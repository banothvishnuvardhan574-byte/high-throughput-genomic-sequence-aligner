"""Tests for the concurrent input and CUDA alignment pipeline."""

from __future__ import annotations

from threading import Event

import pytest

from genomic_aligner.alignment.service import AlignmentService
from genomic_aligner.alignment.smith_waterman import smith_waterman
from genomic_aligner.cuda import CUDANotAvailableError
from genomic_aligner.alignment import service as service_module
from genomic_aligner.ingestion.record import SequenceRecord


class _Pool:
    def __init__(self, stream: object) -> None:
        self.stream = stream

    def __enter__(self) -> _Pool:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        return None


def _record(record_id: str, sequence: str) -> SequenceRecord:
    return SequenceRecord(record_id, "", sequence)


def test_concurrent_pipeline_prefetches_and_preserves_cpu_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    next_batch_ready = Event()
    stream = object()
    records = [
        _record("read-1", "ACGT"),
        _record("read-2", "TTAC"),
        _record("read-3", "GGGG"),
        _record("read-4", "AC"),
        _record("read-5", "TATA"),
    ]

    def input_records(*args: object, **kwargs: object) -> object:
        def generate() -> object:
            for index, record in enumerate(records, start=1):
                if index == 4:
                    next_batch_ready.set()
                yield record

        return generate()

    def align_batch(
        queries: list[str],
        reference: str,
        *,
        match: int,
        mismatch: int,
        gap: int,
        pool: _Pool,
        stream: object,
        timings: dict[str, float] | None,
    ) -> list[object]:
        assert pool.stream is stream
        assert stream is expected_stream
        assert next_batch_ready.wait(timeout=2)
        return [
            smith_waterman(
                query,
                reference,
                match=match,
                mismatch=mismatch,
                gap=gap,
            )
            for query in queries
        ]

    expected_stream = stream
    monkeypatch.setattr(service_module, "require_cuda", lambda: None)
    monkeypatch.setattr(service_module.cuda, "stream", lambda: stream)
    monkeypatch.setattr(service_module, "CUDABufferPool", _Pool)
    monkeypatch.setattr(service_module, "ingest_sequences", input_records)
    monkeypatch.setattr(service_module, "smith_waterman_batch_cuda", align_batch)

    service = AlignmentService(backend="gpu", batch_size=2)
    results = service.align_file_concurrent("reads.fasta", "ACGT")

    assert [result.record_id for result in results] == [
        record.id for record in records
    ]
    assert [result.score for result in results] == [
        smith_waterman(record.sequence, "ACGT").score for record in records
    ]


def test_concurrent_pipeline_propagates_cuda_batch_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(service_module, "require_cuda", lambda: None)
    monkeypatch.setattr(service_module.cuda, "stream", lambda: object())
    monkeypatch.setattr(service_module, "CUDABufferPool", _Pool)
    monkeypatch.setattr(
        service_module,
        "ingest_sequences",
        lambda *args, **kwargs: iter([_record("read-1", "ACGT")]),
    )

    def fail_batch(*args: object, **kwargs: object) -> list[object]:
        raise RuntimeError("CUDA batch failed")

    monkeypatch.setattr(service_module, "smith_waterman_batch_cuda", fail_batch)

    with pytest.raises(RuntimeError, match="CUDA batch failed"):
        AlignmentService(backend="gpu", batch_size=1).align_file_concurrent(
            "reads.fasta", "ACGT"
        )


def test_concurrent_pipeline_requires_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_cuda() -> None:
        raise CUDANotAvailableError("CUDA is unavailable")

    monkeypatch.setattr(service_module, "require_cuda", fail_cuda)

    with pytest.raises(CUDANotAvailableError, match="CUDA is unavailable"):
        AlignmentService(backend="gpu").align_file_concurrent("reads.fasta", "ACGT")


def test_concurrent_pipeline_propagates_prefetch_reader_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken_input(*args: object, **kwargs: object) -> object:
        def generate() -> object:
            yield _record("read-1", "ACGT")
            raise ValueError("invalid FASTA record")

        return generate()

    monkeypatch.setattr(service_module, "require_cuda", lambda: None)
    monkeypatch.setattr(service_module.cuda, "stream", lambda: object())
    monkeypatch.setattr(service_module, "CUDABufferPool", _Pool)
    monkeypatch.setattr(service_module, "ingest_sequences", broken_input)
    monkeypatch.setattr(
        service_module,
        "smith_waterman_batch_cuda",
        lambda queries, reference, **kwargs: [
            smith_waterman(query, reference) for query in queries
        ],
    )
    completed: list[str] = []
    service = AlignmentService(backend="gpu", batch_size=1)

    with pytest.raises(ValueError, match="invalid FASTA record"):
        list(
            service.iter_align_concurrent(
                "reads.fasta",
                "ACGT",
                on_progress=lambda index, result: completed.append(result.record_id),
            )
        )

    assert completed == ["read-1"]
