"""Unit and integration tests for chunked FASTA/FASTQ ingestion."""

from pathlib import Path

import pytest

from genomic_aligner.ingestion import (
    SequenceRecord,
    align_records_to_reference,
    chunk_records,
    ingest_sequences,
    parse_fasta_chunked,
    parse_fastq_chunked,
)


def test_fasta_single_and_multiple_records(tmp_path: Path) -> None:
    single = tmp_path / "single.fasta"
    single.write_text(">seq1 description here\nACGT\nACGT\n", encoding="utf-8")
    records = list(parse_fasta_chunked(single))
    assert records == [
        SequenceRecord(id="seq1", description="description here", sequence="ACGTACGT")
    ]

    multi = tmp_path / "multi.fa"
    multi.write_text(
        ">s1\nACGT\n\n>s2 second\nTTTT\nGGGG\n",
        encoding="utf-8",
    )
    records_multi = list(ingest_sequences(multi))
    assert [r.id for r in records_multi] == ["s1", "s2"]
    assert [r.sequence for r in records_multi] == ["ACGT", "TTTTGGGG"]


def test_fastq_single_and_multiple_records(tmp_path: Path) -> None:
    fq = tmp_path / "reads.fastq"
    fq.write_text(
        "@r1 lane1\nACGT\n+\nIIII\n@r2\nGGGG\n+\nHHHH\n",
        encoding="utf-8",
    )
    records = list(ingest_sequences(fq))
    assert records == [
        SequenceRecord(id="r1", description="lane1", sequence="ACGT", quality="IIII"),
        SequenceRecord(id="r2", description="", sequence="GGGG", quality="HHHH"),
    ]


@pytest.mark.parametrize("chunk_size", [1, 3, 7, 16])
def test_small_chunk_sizes_and_boundary_splits(tmp_path: Path, chunk_size: int) -> None:
    fasta = tmp_path / "split.fasta"
    fasta.write_text(">seqA\nACGTACGT\n>seqB\nTTTTCCCC\n", encoding="utf-8")
    fa_records = list(parse_fasta_chunked(fasta, chunk_size=chunk_size))
    assert [r.sequence for r in fa_records] == ["ACGTACGT", "TTTTCCCC"]

    fastq = tmp_path / "split.fq"
    fastq.write_text(
        "@read1\nACGTACGT\n+\nIIIIIIII\n@read2\nTTTTCCCC\n+\nHHHHHHHH\n",
        encoding="utf-8",
    )
    fq_records = list(parse_fastq_chunked(fastq, chunk_size=chunk_size))
    assert [r.sequence for r in fq_records] == ["ACGTACGT", "TTTTCCCC"]
    assert [r.quality for r in fq_records] == ["IIIIIIII", "HHHHHHHH"]


def test_empty_files_raise_value_error(tmp_path: Path) -> None:
    empty_fa = tmp_path / "empty.fasta"
    empty_fa.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="No FASTA records"):
        list(parse_fasta_chunked(empty_fa))

    empty_fq = tmp_path / "empty.fastq"
    empty_fq.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="No FASTQ records"):
        list(parse_fastq_chunked(empty_fq))


def test_empty_sequences_handling(tmp_path: Path) -> None:
    fa = tmp_path / "empty_seq.fasta"
    fa.write_text(">s1\n\n>s2\nACGT\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        list(parse_fasta_chunked(fa, allow_empty_sequence=False))

    records = list(parse_fasta_chunked(fa, allow_empty_sequence=True))
    assert [r.sequence for r in records] == ["", "ACGT"]


def test_invalid_fasta_headers_and_structure(tmp_path: Path) -> None:
    no_header = tmp_path / "no_header.fasta"
    no_header.write_text("ACGT\n", encoding="utf-8")
    with pytest.raises(ValueError, match="before header"):
        list(parse_fasta_chunked(no_header))

    empty_header = tmp_path / "empty_header.fasta"
    empty_header.write_text(">   \nACGT\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Empty FASTA header"):
        list(parse_fasta_chunked(empty_header))


def test_malformed_fastq_records(tmp_path: Path) -> None:
    incomplete = tmp_path / "incomplete.fastq"
    incomplete.write_text("@r1\nACGT\n+\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Incomplete FASTQ record"):
        list(parse_fastq_chunked(incomplete))

    bad_prefix = tmp_path / "bad_prefix.fastq"
    bad_prefix.write_text("r1\nACGT\n+\nIIII\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must start with '@'"):
        list(parse_fastq_chunked(bad_prefix))

    bad_sep = tmp_path / "bad_sep.fastq"
    bad_sep.write_text("@r1\nACGT\n-\nIIII\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must start with '\\+'"):
        list(parse_fastq_chunked(bad_sep))


def test_fastq_quality_mismatch_and_invalid_chars(tmp_path: Path) -> None:
    mismatch = tmp_path / "mismatch.fastq"
    mismatch.write_text("@r1\nACGT\n+\nIII\n", encoding="utf-8")
    with pytest.raises(ValueError, match="lengths differ"):
        list(parse_fastq_chunked(mismatch))

    invalid_seq = tmp_path / "invalid_seq.fasta"
    invalid_seq.write_text(">r1\nACGT123\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid sequence character"):
        list(parse_fasta_chunked(invalid_seq))


def test_large_synthetic_input_streamed_incrementally(tmp_path: Path) -> None:
    large_fa = tmp_path / "large.fasta"
    num_records = 2000
    with large_fa.open("w", encoding="utf-8") as handle:
        for idx in range(num_records):
            handle.write(f">read_{idx}\nACGTACGTACGT\n")

    batches = list(chunk_records(parse_fasta_chunked(large_fa, chunk_size=128), 250))
    assert len(batches) == 8
    assert sum(len(b) for b in batches) == num_records
    assert batches[0][0].id == "read_0"
    assert batches[-1][-1].id == f"read_{num_records - 1}"


def test_integration_with_smith_waterman(tmp_path: Path) -> None:
    fq = tmp_path / "queries.fastq"
    fq.write_text(
        "@q1\nTTTTACGTGGGG\n+\nIIIIIIIIIIII\n@q2\nACGTACGT\n+\nHHHHHHHH\n",
        encoding="utf-8",
    )
    aligned = list(align_records_to_reference(ingest_sequences(fq, chunk_size=10), "AAAACGTCCC"))
    assert len(aligned) == 2
    rec1, res1 = aligned[0]
    assert rec1.id == "q1"
    assert res1.aligned_seq1 == "ACGT"
    assert res1.score == 8
