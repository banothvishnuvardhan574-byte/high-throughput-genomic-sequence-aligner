"""Validation helpers for genomic sequence inputs."""

from pathlib import Path


DNA_ALPHABET = frozenset("ACGTN")
IUPAC_DNA_ALPHABET = frozenset("ACGTRYSWKMBVDHN")
SUPPORTED_SEQUENCE_EXTENSIONS = frozenset(
    {".fasta", ".fa", ".fastq", ".fq"}
)


def validate_dna_sequence(
    sequence: str,
    *,
    allow_iupac: bool = True,
    allow_empty: bool = False,
) -> str:
    """Normalize and validate a DNA sequence."""
    if not isinstance(sequence, str):
        raise TypeError("DNA sequence must be a string")

    normalized = "".join(sequence.split()).upper()
    if not normalized:
        if allow_empty:
            return normalized
        raise ValueError("DNA sequence cannot be empty")

    alphabet = IUPAC_DNA_ALPHABET if allow_iupac else DNA_ALPHABET
    invalid = sorted(set(normalized) - alphabet)
    if invalid:
        raise ValueError(
            "Invalid DNA character(s): " + ", ".join(repr(char) for char in invalid)
        )
    return normalized


def validate_quality_scores(
    sequence: str,
    quality: str,
) -> str:
    """Validate FASTQ quality length and printable ASCII range."""
    if len(sequence) != len(quality):
        raise ValueError(
            f"FASTQ sequence and quality lengths differ: "
            f"{len(sequence)} != {len(quality)}"
        )
    invalid = sorted({ord(char) for char in quality if ord(char) < 33 or ord(char) > 126})
    if invalid:
        raise ValueError(
            "FASTQ quality scores must use printable ASCII characters"
        )
    return quality


def detect_sequence_format(file_path: str | Path) -> str:
    """Validate the path and determine FASTA or FASTQ format."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Sequence file does not exist: {path}")
    if not path.is_file():
        raise ValueError(f"Sequence input is not a file: {path}")
    if path.suffix.lower() not in SUPPORTED_SEQUENCE_EXTENSIONS:
        raise ValueError(
            f"Unsupported sequence file format: {path.suffix or '(none)'}"
        )

    suffix = path.suffix.lower()
    return "fasta" if suffix in {".fasta", ".fa"} else "fastq"
