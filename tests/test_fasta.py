"""Tests for FASTA parsing."""

from pathlib import Path

import pytest

from src.parsers.fasta import parse_fasta


def test_parse_fasta_yields_streaming_records(tmp_path: Path) -> None:
    fasta_file = tmp_path / "test.fasta"
    fasta_file.write_text(
        ">record_1 description\nacgt\nNRY\n>record_2\nTTAA\n",
        encoding="utf-8",
    )

    records = list(parse_fasta(fasta_file))

    assert records == [
        {
            "id": "record_1",
            "description": "description",
            "sequence": "ACGTNRY",
        },
        {
            "id": "record_2",
            "description": "",
            "sequence": "TTAA",
        },
    ]


def test_parse_fasta_rejects_sequence_before_header(tmp_path: Path) -> None:
    fasta_file = tmp_path / "invalid.fa"
    fasta_file.write_text("ACGT\n>record\nACGT\n", encoding="utf-8")

    with pytest.raises(ValueError, match="before a header"):
        list(parse_fasta(fasta_file))


def test_parse_fasta_rejects_empty_file(tmp_path: Path) -> None:
    fasta_file = tmp_path / "empty.fasta"
    fasta_file.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="No FASTA records"):
        list(parse_fasta(fasta_file))

