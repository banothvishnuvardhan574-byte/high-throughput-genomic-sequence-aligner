"""End-to-end tests for sequence files flowing through local alignment."""

import json
import sys
from pathlib import Path

import pytest

from src.main import main
from src.services.alignment_service import align_sequence_file


REFERENCE = {"id": "ref-1", "description": "reference", "sequence": "ACGTCCGG"}


def test_fasta_records_flow_through_alignment(tmp_path: Path) -> None:
    fasta_file = tmp_path / "reads.fasta"
    fasta_file.write_text(">read-1\nacgt\n", encoding="utf-8")

    results = list(align_sequence_file(fasta_file, REFERENCE))

    assert len(results) == 1
    assert results[0].to_dict() == {
        "query_id": "read-1",
        "reference_id": "ref-1",
        "score": 8,
        "aligned_sequence_1": "ACGT",
        "aligned_sequence_2": "ACGT",
        "identity_percentage": 100.0,
    }


def test_fastq_records_flow_through_alignment(tmp_path: Path) -> None:
    fastq_file = tmp_path / "reads.fastq"
    fastq_file.write_text("@read-2 sample\nCCGG\n+\nIIII\n", encoding="utf-8")

    results = list(align_sequence_file(fastq_file, REFERENCE))

    assert results[0].query_id == "read-2"
    assert results[0].alignment.score == 8


def test_malformed_fasta_fails_during_pipeline_validation(tmp_path: Path) -> None:
    fasta_file = tmp_path / "invalid.fasta"
    fasta_file.write_text("ACGT\n>read-1\nACGT\n", encoding="utf-8")

    with pytest.raises(ValueError, match="before a header"):
        list(align_sequence_file(fasta_file, REFERENCE))


def test_pipeline_processes_multiple_records_in_order(tmp_path: Path) -> None:
    fasta_file = tmp_path / "multiple.fa"
    fasta_file.write_text(">read-1\nACGT\n>read-2\nCCGG\n", encoding="utf-8")

    results = list(align_sequence_file(fasta_file, REFERENCE))

    assert [result.query_id for result in results] == ["read-1", "read-2"]
    assert [result.alignment.score for result in results] == [8, 8]


def test_cli_outputs_json_alignment_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    reference_file = tmp_path / "reference.fa"
    reference_file.write_text(">ref-cli\nACGT\n", encoding="utf-8")
    query_file = tmp_path / "query.fq"
    query_file.write_text("@read-cli\nACGT\n+\nIIII\n", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        ["src.main", str(query_file), "--align-to", str(reference_file)],
    )

    main()

    output = capsys.readouterr().out.splitlines()
    result = json.loads(output[-1])
    assert result["query_id"] == "read-cli"
    assert result["reference_id"] == "ref-cli"
    assert result["score"] == 8
