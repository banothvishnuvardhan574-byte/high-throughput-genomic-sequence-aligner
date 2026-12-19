"""Data structures for ingested genomic sequence records."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SequenceRecord:
    """A validated FASTA or FASTQ sequence record."""

    id: str
    description: str
    sequence: str
    quality: str | None = None
