"""Validation helpers for genomic sequence ingestion."""

from __future__ import annotations

from pathlib import Path

DNA_ALPHABET = frozenset("ACGTN")
IUPAC_DNA_ALPHABET = frozenset("ACGTRYSWKMBVDHN")
SUPPORTED_EXTENSIONS = frozenset({".fasta", ".fa", ".fastq", ".fq"})


def validate_sequence(
    sequence: str,
    *,
    allow_iupac: bool = True,
    allow_empty: bool = False,
) -> str:
    """Normalize and validate a DNA sequence string."""
    if not isinstance(sequence, str):
        raise TypeError("Sequence must be a string")

    normalized = "".join(sequence.split()).upper()
    if not normalized:
        if allow_empty:
            return normalized
        raise ValueError("Sequence cannot be empty")

    alphabet = IUPAC_DNA_ALPHABET if allow_iupac else DNA_ALPHABET
    invalid = sorted(set(normalized) - alphabet)
    if invalid:
        chars = ", ".join(repr(ch) for ch in invalid)
        raise ValueError(f"Invalid sequence character(s): {chars}")
    return normalized


def validate_quality(sequence: str, quality: str) -> str:
    """Validate FASTQ quality length and printable ASCII range (33..126)."""
    if len(sequence) != len(quality):
        raise ValueError(
            f"FASTQ sequence and quality lengths differ: "
            f"{len(sequence)} != {len(quality)}"
        )
    if any(ord(ch) < 33 or ord(ch) > 126 for ch in quality):
        raise ValueError("FASTQ quality scores must use printable ASCII characters")
    return quality


def detect_format(file_path: str | Path) -> str:
    """Validate the path and return 'fasta' or 'fastq'."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Sequence file does not exist: {path}")
    if not path.is_file():
        raise ValueError(f"Sequence input is not a file: {path}")

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported sequence file format: {suffix or '(none)'}")
    return "fasta" if suffix in {".fasta", ".fa"} else "fastq"
