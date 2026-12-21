"""Chunked FASTA/FASTQ ingestion for genomic_aligner."""

from genomic_aligner.ingestion.chunk_reader import (
    DEFAULT_CHUNK_SIZE,
    chunk_records,
    iter_lines_chunked,
    iter_lines_streaming,
    iter_text_chunks,
)
from genomic_aligner.ingestion.fasta_parser import IngestionMethod, parse_fasta_chunked
from genomic_aligner.ingestion.fastq_parser import parse_fastq_chunked
from genomic_aligner.ingestion.mmap_reader import iter_lines_mmap, iter_mmap_chunks
from genomic_aligner.ingestion.pipeline import (
    align_records_to_reference,
    ingest_sequences,
)
from genomic_aligner.ingestion.record import SequenceRecord
from genomic_aligner.ingestion.validator import (
    detect_format,
    validate_quality,
    validate_sequence,
)

__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "IngestionMethod",
    "SequenceRecord",
    "align_records_to_reference",
    "chunk_records",
    "detect_format",
    "ingest_sequences",
    "iter_lines_chunked",
    "iter_lines_mmap",
    "iter_lines_streaming",
    "iter_mmap_chunks",
    "iter_text_chunks",
    "parse_fasta_chunked",
    "parse_fastq_chunked",
    "validate_quality",
    "validate_sequence",
]
