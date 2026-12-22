"""Comprehensive end-to-end tests for the CPU alignment pipeline and CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from genomic_aligner.alignment.service import (
    AlignmentService,
    StructuredAlignmentResult,
    load_reference_sequence,
)
from genomic_aligner.alignment.smith_waterman import ScoringConfig, smith_waterman
from main import main as cli_main


def _write_file(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path


def test_single_sequence_fasta_alignment_against_baseline(tmp_path: Path) -> None:
    query = "TTACGTACGTAA"
    ref = "ACGTACGT"
    fasta = _write_file(tmp_path / "single.fasta", f">seq1 test description\n{query}\n")
    ref_file = _write_file(tmp_path / "ref.fasta", f">ref1\n{ref}\n")

    service = AlignmentService()
    results = service.align_file(fasta, ref_file)

    assert len(results) == 1
    res = results[0]
    baseline = smith_waterman(query, ref)

    assert isinstance(res, StructuredAlignmentResult)
    assert res.record_id == "seq1"
    assert res.description == "test description"
    assert res.score == baseline.score
    assert res.aligned_query == baseline.aligned_seq1
    assert res.aligned_reference == baseline.aligned_seq2
    assert res.query_start == baseline.start1
    assert res.query_end == baseline.end1
    assert res.reference_start == baseline.start2
    assert res.reference_end == baseline.end2
    assert res.identity == pytest.approx(1.0)


def test_multiple_sequence_fasta_and_raw_reference(tmp_path: Path) -> None:
    fasta = _write_file(
        tmp_path / "multi.fasta",
        ">r1\nACGTACGT\n>r2\nGGGGGGGG\n>r3\nTTACGTAA\n",
    )
    service = AlignmentService(scoring=ScoringConfig(match=3, mismatch=-2, gap=-3))
    results = service.align_file(fasta, "ACGTACGT")

    assert [r.record_id for r in results] == ["r1", "r2", "r3"]
    assert results[0].score == 24
    assert results[0].identity == pytest.approx(1.0)
    assert results[1].score == 3
    assert results[2].score == 15


def test_fastq_input_alignment(tmp_path: Path) -> None:
    fastq = _write_file(
        tmp_path / "reads.fastq",
        "@read_1\nACGTACGT\n+\nIIIIIIII\n@read_2\nTTTTTTTT\n+\nIIIIIIII\n",
    )
    service = AlignmentService()
    results = service.align_file(fastq, "ACGTACGT")

    assert len(results) == 2
    assert results[0].record_id == "read_1"
    assert results[0].score == 16
    assert results[1].record_id == "read_2"
    assert results[1].score == 2


@pytest.mark.parametrize("method", ["streaming", "chunked", "mmap"])
def test_ingestion_methods_produce_identical_results(tmp_path: Path, method: str) -> None:
    fasta = _write_file(
        tmp_path / "reads.fasta",
        ">s1\nACGTACGT\n>s2\nACGTTTACGT\n>s3\nGGGGACGTCCCC\n",
    )
    service = AlignmentService(method=method, chunk_size=7)  # type: ignore[arg-type]
    results = service.align_file(fasta, "ACGTACGT")

    assert len(results) == 3
    assert [r.record_id for r in results] == ["s1", "s2", "s3"]
    assert [r.score for r in results] == [16, 12, 9]


def test_consistency_across_all_three_ingestion_methods(tmp_path: Path) -> None:
    fastq = _write_file(
        tmp_path / "reads.fastq",
        "@q1\nACGTACGT\n+\nIIIIIIII\n@q2\nTTACGTAA\n+\nIIIIIIII\n",
    )
    ref = "ACGTACGT"
    streaming = AlignmentService(method="streaming").align_file(fastq, ref)
    chunked = AlignmentService(method="chunked", chunk_size=5).align_file(fastq, ref)
    mapped = AlignmentService(method="mmap", chunk_size=5).align_file(fastq, ref)

    assert streaming == chunked == mapped


def test_empty_input_raises_value_error(tmp_path: Path) -> None:
    empty = _write_file(tmp_path / "empty.fasta", "")
    service = AlignmentService()
    with pytest.raises(ValueError):
        service.align_file(empty, "ACGT")


def test_invalid_sequence_raises_value_error(tmp_path: Path) -> None:
    bad_fasta = _write_file(tmp_path / "bad.fasta", ">s1\nACGT123\n")
    service = AlignmentService()
    with pytest.raises(ValueError):
        service.align_file(bad_fasta, "ACGT")


def test_missing_reference_file_raises_file_not_found(tmp_path: Path) -> None:
    fasta = _write_file(tmp_path / "reads.fasta", ">s1\nACGT\n")
    missing_ref = tmp_path / "does_not_exist.fasta"
    service = AlignmentService()
    with pytest.raises(FileNotFoundError):
        service.align_file(fasta, missing_ref)


def test_malformed_fastq_record_raises_value_error(tmp_path: Path) -> None:
    malformed = _write_file(
        tmp_path / "bad.fastq",
        "@read1\nACGT\n-\nIIII\n",
    )
    service = AlignmentService()
    with pytest.raises(ValueError):
        service.align_file(malformed, "ACGT")


def test_load_reference_sequence_rejects_multi_record_file(tmp_path: Path) -> None:
    multi_ref = _write_file(tmp_path / "multi_ref.fasta", ">r1\nACGT\n>r2\nTGCA\n")
    with pytest.raises(ValueError, match="exactly one"):
        load_reference_sequence(multi_ref)


def test_large_synthetic_input_processed_incrementally(tmp_path: Path) -> None:
    num_records = 250
    lines = [f">rec_{i}\nACGTACGTACGT\n" for i in range(num_records)]
    large_fasta = _write_file(tmp_path / "large.fasta", "".join(lines))

    seen_progress: list[int] = []
    service = AlignmentService(method="chunked", chunk_size=128)
    iterator = service.iter_align(
        large_fasta,
        "ACGTACGTACGT",
        on_progress=lambda idx, _res: seen_progress.append(idx),
    )

    count = 0
    for res in iterator:
        count += 1
        assert res.score == 24
        assert res.identity == pytest.approx(1.0)

    assert count == num_records
    assert seen_progress == list(range(1, num_records + 1))


def test_cli_argument_validation_and_execution(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fasta = _write_file(tmp_path / "in.fasta", ">seqA\nACGTACGT\n")
    ref = _write_file(tmp_path / "ref.fasta", ">refA\nACGTACGT\n")

    exit_code = cli_main(
        [
            "--input",
            str(fasta),
            "--reference",
            str(ref),
            "--method",
            "mmap",
            "--chunk-size",
            "16",
            "--match",
            "2",
            "--mismatch",
            "-1",
            "--gap",
            "-2",
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out.strip())
    assert payload["record_id"] == "seqA"
    assert payload["score"] == 16
    assert payload["identity"] == pytest.approx(1.0)


def test_cli_rejects_missing_paired_argument(tmp_path: Path) -> None:
    fasta = _write_file(tmp_path / "in.fasta", ">seqA\nACGT\n")
    with pytest.raises(SystemExit) as exc_info:
        cli_main(["--input", str(fasta)])
    assert exc_info.value.code != 0


def test_cli_help_exits_zero() -> None:
    proc = subprocess.run(
        [sys.executable, "main.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--input" in proc.stdout
    assert "--reference" in proc.stdout
    assert "--method" in proc.stdout
