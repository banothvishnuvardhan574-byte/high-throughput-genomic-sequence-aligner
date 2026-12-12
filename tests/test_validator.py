"""Tests for genomic sequence validation."""

from pathlib import Path

import pytest

from src.ingestion.validator import (
    detect_sequence_format,
    validate_dna_sequence,
    validate_quality_scores,
)


def test_validate_dna_sequence_normalizes_and_accepts_iupac() -> None:
    assert validate_dna_sequence(" acgtNryk ") == "ACGTNRYK"


def test_validate_dna_sequence_rejects_invalid_characters() -> None:
    with pytest.raises(ValueError, match="Invalid DNA"):
        validate_dna_sequence("ACGX")


def test_validate_quality_scores_rejects_mismatch() -> None:
    with pytest.raises(ValueError, match="lengths differ"):
        validate_quality_scores("ACGT", "III")


def test_detect_sequence_format(tmp_path: Path) -> None:
    fasta_file = tmp_path / "reads.FA"
    fasta_file.write_text(">read\nACGT\n", encoding="utf-8")

    assert detect_sequence_format(fasta_file) == "fasta"


def test_reject_unsupported_or_missing_files(tmp_path: Path) -> None:
    text_file = tmp_path / "reads.txt"
    text_file.write_text("ACGT", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported"):
        detect_sequence_format(text_file)
    with pytest.raises(FileNotFoundError):
        detect_sequence_format(tmp_path / "missing.fastq")
