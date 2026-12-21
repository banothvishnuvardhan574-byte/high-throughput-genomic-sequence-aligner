"""Chunked, streaming FASTQ parser."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from genomic_aligner.ingestion.chunk_reader import DEFAULT_CHUNK_SIZE
from genomic_aligner.ingestion.fasta_parser import IngestionMethod, _select_line_iterator
from genomic_aligner.ingestion.record import SequenceRecord
from genomic_aligner.ingestion.validator import validate_quality, validate_sequence


def parse_fastq_chunked(
    file_path: str | Path,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    allow_empty_sequence: bool = False,
    method: IngestionMethod = "chunked",
) -> Iterator[SequenceRecord]:
    """Yield validated FASTQ records incrementally using the selected method."""
    path = Path(file_path)
    lines_iter = _select_line_iterator(path, method=method, chunk_size=chunk_size)
    record_number = 0
    saw_record = False

    while True:
        header = None
        for line in lines_iter:
            if line.strip():
                header = line
                break
        if header is None:
            break

        saw_record = True
        record_number += 1

        try:
            sequence = next(lines_iter)
            separator = next(lines_iter)
            quality = next(lines_iter)
        except StopIteration as exc:
            raise ValueError(
                f"Incomplete FASTQ record {record_number}: {path}"
            ) from exc

        if not header.startswith("@"):
            raise ValueError(
                f"FASTQ record {record_number} must start with '@': {path}"
            )
        if not separator.startswith("+"):
            raise ValueError(
                f"FASTQ record {record_number} separator must start with '+': {path}"
            )

        header_text = header[1:].strip()
        if not header_text:
            raise ValueError(
                f"Empty FASTQ header in record {record_number}: {path}"
            )

        parts = header_text.split(maxsplit=1)
        validated_seq = validate_sequence(sequence, allow_empty=allow_empty_sequence)
        validated_qual = validate_quality(validated_seq, quality.strip())

        yield SequenceRecord(
            id=parts[0],
            description=parts[1] if len(parts) == 2 else "",
            sequence=validated_seq,
            quality=validated_qual,
        )

    if not saw_record:
        raise ValueError(f"No FASTQ records found in file: {path}")
