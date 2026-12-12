"""Streaming parsers for genomic sequence file formats."""

from src.parsers.fasta import FastaRecord, parse_fasta

__all__ = ["FastaRecord", "parse_fasta"]

