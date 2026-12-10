"""Tests for FASTA and FASTQ sequence input."""

import sys
from pathlib import Path

import pytest

from src.config import DATA_DIR
from src.main import main
from src.sequence_reader import read_sequences


def test_read_fasta_sample() -> None:
    """Read all three records from the synthetic FASTA sample."""
    sequences = read_sequences(DATA_DIR / "sample.fasta")

    assert len(sequences) == 3
    assert sequences[0] == {
        "id": "sequence_1",
        "sequence": "ATGCGTACGTAGCTAGCTAG",
        "length": 20,
    }


def test_read_fastq_sample() -> None:
    """Read both records from the synthetic FASTQ sample."""
    sequences = read_sequences(DATA_DIR / "sample.fastq")

    assert len(sequences) == 2
    assert sequences[0]["id"] == "sequence_1"
    assert sequences[0]["length"] == 20


def test_read_sequences_accepts_path_objects(tmp_path: Path) -> None:
    """Accept Path inputs and case-insensitive FASTA extensions."""
    sequence_file = tmp_path / "sequences.FA"
    sequence_file.write_text(">example\nACGT\n", encoding="utf-8")

    assert read_sequences(sequence_file) == [
        {"id": "example", "sequence": "ACGT", "length": 4}
    ]


def test_read_fq_extension(tmp_path: Path) -> None:
    """Parse FASTQ data when the short .fq extension is used."""
    sequence_file = tmp_path / "sequences.fq"
    sequence_file.write_text("@example\nACGT\n+\nIIII\n", encoding="utf-8")

    assert read_sequences(sequence_file) == [
        {"id": "example", "sequence": "ACGT", "length": 4}
    ]


def test_read_sequences_rejects_mismatched_fastq_quality(tmp_path: Path) -> None:
    """Propagate Biopython's format error for invalid FASTQ records."""
    sequence_file = tmp_path / "invalid.fastq"
    sequence_file.write_text("@example\nACGT\n+\nIII\n", encoding="utf-8")

    with pytest.raises(ValueError):
        read_sequences(sequence_file)


def test_read_sequences_rejects_unsupported_extensions(tmp_path: Path) -> None:
    """Explain unsupported input formats instead of silently parsing them."""
    sequence_file = tmp_path / "sequences.txt"
    sequence_file.write_text(">example\nACGT\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported sequence file format"):
        read_sequences(sequence_file)


def test_cli_reports_missing_input_as_usage_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Report input file errors through argparse instead of a traceback."""
    missing_file = tmp_path / "missing.fasta"
    monkeypatch.setattr(sys, "argv", ["src.main", str(missing_file)])

    with pytest.raises(SystemExit) as exc_info:
        main()

    assert exc_info.value.code == 2
    assert str(missing_file) in capsys.readouterr().err
