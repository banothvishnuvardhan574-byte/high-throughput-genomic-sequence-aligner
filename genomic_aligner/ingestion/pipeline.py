"""Streaming ingestion pipeline and Smith-Waterman integration."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

from genomic_aligner.alignment.smith_waterman import AlignmentResult, smith_waterman
from genomic_aligner.ingestion.chunk_reader import DEFAULT_CHUNK_SIZE
from genomic_aligner.ingestion.fasta_parser import IngestionMethod, parse_fasta_chunked
from genomic_aligner.ingestion.fastq_parser import parse_fastq_chunked
from genomic_aligner.ingestion.record import SequenceRecord
from genomic_aligner.ingestion.validator import detect_format, validate_sequence


def ingest_sequences(
    file_path: str | Path,
    *,
    method: IngestionMethod = "chunked",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    allow_empty_sequence: bool = False,
    file_format: str | None = None,
) -> Iterator[SequenceRecord]:
    """Auto-detect FASTA/FASTQ format (or use file_format) and yield validated records incrementally."""
    fmt = file_format.lower() if file_format is not None else detect_format(file_path)
    if fmt not in {"fasta", "fastq"}:
        raise ValueError(f"Unsupported sequence format: {fmt!r}")
    if fmt == "fasta":
        return parse_fasta_chunked(
            file_path,
            chunk_size=chunk_size,
            allow_empty_sequence=allow_empty_sequence,
            method=method,
        )
    return parse_fastq_chunked(
        file_path,
        chunk_size=chunk_size,
        allow_empty_sequence=allow_empty_sequence,
        method=method,
    )


def align_records_to_reference(
    records: Iterable[SequenceRecord],
    reference_sequence: str,
    *,
    match: int = 2,
    mismatch: int = -1,
    gap: int = -2,
) -> Iterator[tuple[SequenceRecord, AlignmentResult]]:
    """Stream ingested SequenceRecords through the Smith-Waterman aligner."""
    ref = validate_sequence(reference_sequence, allow_empty=False)
    for record in records:
        result = smith_waterman(
            record.sequence,
            ref,
            match=match,
            mismatch=mismatch,
            gap=gap,
        )
        yield record, result
