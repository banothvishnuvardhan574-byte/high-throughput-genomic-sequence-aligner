"""Streaming parsers for genomic sequence file formats."""

from src.parsers.fasta import FastaRecord, parse_fasta
from src.parsers.fastq import FastqRecord, parse_fastq

__all__ = [
    "FastaRecord",
    "FastqRecord",
    "parse_fasta",
    "parse_fastq",
]

