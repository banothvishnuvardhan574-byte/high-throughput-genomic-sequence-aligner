"""Tests for FASTQ parsing."""

from pathlib import Path

import pytest

from src.parsers.fastq import parse_fastq


def test_parse_fastq_preserves_quality_scores(tmp_path: Path) -> None:
    fastq_file = tmp_path / "test.fastq"
    fastq_file.write_text(
        "@read_1 sample\nacgt\n+\nIIII\n",
        encoding="utf-8",
    )

    records = list(parse_fastq(fastq_file))

    assert records == [
        {
            "id": "read_1",
            "description": "sample",
            "sequence": "ACGT",
            "quality": "IIII",
        }
    ]


def test_parse_fastq_rejects_quality_length_mismatch(tmp_path: Path) -> None:
    fastq_file = tmp_path / "invalid.fastq"
    fastq_file.write_text("@read\nACGT\n+\nIII\n", encoding="utf-8")

    with pytest.raises(ValueError, match="lengths differ"):
        list(parse_fastq(fastq_file))


def test_parse_fastq_rejects_bad_separator(tmp_path: Path) -> None:
    fastq_file = tmp_path / "invalid.fq"
    fastq_file.write_text("@read\nACGT\n-\nIIII\n", encoding="utf-8")

    with pytest.raises(ValueError, match="separator"):
        list(parse_fastq(fastq_file))

