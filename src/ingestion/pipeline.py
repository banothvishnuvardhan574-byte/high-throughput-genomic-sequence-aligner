"""Format detection and normalized sequence-record ingestion."""

from collections.abc import Iterator
from pathlib import Path
from typing import NotRequired, TypedDict

from src.ingestion.validator import detect_sequence_format
from src.parsers.fasta import parse_fasta
from src.parsers.fastq import parse_fastq


class SequenceRecord(TypedDict):
    """Normalized FASTA or FASTQ record."""

    id: str
    description: str
    sequence: str
    quality: NotRequired[str]


def iter_sequence_records(file_path: str | Path) -> Iterator[SequenceRecord]:
    """Yield validated records from a FASTA or FASTQ file."""
    sequence_format = detect_sequence_format(file_path)
    parser = parse_fasta if sequence_format == "fasta" else parse_fastq
    yield from parser(file_path)
