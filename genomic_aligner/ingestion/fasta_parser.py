"""Chunked, streaming FASTA parser."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Literal

from genomic_aligner.ingestion.chunk_reader import (
    DEFAULT_CHUNK_SIZE,
    iter_lines_chunked,
    iter_lines_streaming,
)
from genomic_aligner.ingestion.mmap_reader import iter_lines_mmap
from genomic_aligner.ingestion.record import SequenceRecord
from genomic_aligner.ingestion.validator import validate_sequence

IngestionMethod = Literal["streaming", "chunked", "mmap"]


def _select_line_iterator(
    file_path: Path,
    method: IngestionMethod,
    chunk_size: int,
) -> Iterator[str]:
    if method == "streaming":
        return iter_lines_streaming(file_path)
    if method == "chunked":
        return iter_lines_chunked(file_path, chunk_size=chunk_size)
    if method == "mmap":
        return iter_lines_mmap(file_path, chunk_size=chunk_size)
    raise ValueError(f"Unsupported ingestion method: {method!r}")


def parse_fasta_chunked(
    file_path: str | Path,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    allow_empty_sequence: bool = False,
    method: IngestionMethod = "chunked",
) -> Iterator[SequenceRecord]:
    """Yield validated FASTA records incrementally using the selected method."""
    path = Path(file_path)
    record_id: str | None = None
    description = ""
    sequence_parts: list[str] = []
    saw_header = False

    for line_number, raw_line in enumerate(
        _select_line_iterator(path, method=method, chunk_size=chunk_size), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue

        if line.startswith(">"):
            saw_header = True
            if record_id is not None:
                yield SequenceRecord(
                    id=record_id,
                    description=description,
                    sequence=validate_sequence(
                        "".join(sequence_parts), allow_empty=allow_empty_sequence
                    ),
                )
            header = line[1:].strip()
            if not header:
                raise ValueError(f"Empty FASTA header at line {line_number}: {path}")
            parts = header.split(maxsplit=1)
            record_id = parts[0]
            description = parts[1] if len(parts) == 2 else ""
            sequence_parts = []
        else:
            if record_id is None:
                raise ValueError(
                    f"FASTA sequence found before header at line {line_number}: {path}"
                )
            sequence_parts.append("".join(line.split()))

    if not saw_header:
        raise ValueError(f"No FASTA records found in file: {path}")

    if record_id is not None:
        yield SequenceRecord(
            id=record_id,
            description=description,
            sequence=validate_sequence(
                "".join(sequence_parts), allow_empty=allow_empty_sequence
            ),
        )
