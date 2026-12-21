"""Tests for memory-mapped (mmap) FASTA/FASTQ ingestion and method equivalence."""

from pathlib import Path

import pytest

from genomic_aligner.ingestion import (
    SequenceRecord,
    ingest_sequences,
    iter_mmap_chunks,
)


def test_mmap_fasta_and_fastq_multiple_records(tmp_path: Path) -> None:
    fa = tmp_path / "sample.fasta"
    fa.write_text(">s1 desc\nACGT\nTGCA\n>s2\nGGGG\n", encoding="utf-8")
    assert list(ingest_sequences(fa, method="mmap")) == [
        SequenceRecord(id="s1", description="desc", sequence="ACGTTGCA"),
        SequenceRecord(id="s2", description="", sequence="GGGG"),
    ]

    fq = tmp_path / "sample.fastq"
    fq.write_text(
        "@r1 lane1\nACGT\n+\nIIII\n@r2\nTTTT\n+\nHHHH\n",
        encoding="utf-8",
    )
    assert list(ingest_sequences(fq, method="mmap")) == [
        SequenceRecord(id="r1", description="lane1", sequence="ACGT", quality="IIII"),
        SequenceRecord(id="r2", description="", sequence="TTTT", quality="HHHH"),
    ]


@pytest.mark.parametrize("chunk_size", [1, 3, 7, 16])
def test_mmap_records_crossing_chunk_boundaries(tmp_path: Path, chunk_size: int) -> None:
    fa = tmp_path / "split.fa"
    fa.write_text(">a\nACGTACGT\n>b\nTTTTCCCC\n", encoding="utf-8")
    records = list(ingest_sequences(fa, method="mmap", chunk_size=chunk_size))
    assert [r.sequence for r in records] == ["ACGTACGT", "TTTTCCCC"]


def test_mmap_empty_file_and_small_file(tmp_path: Path) -> None:
    empty = tmp_path / "empty.fasta"
    empty.write_text("", encoding="utf-8")
    assert list(iter_mmap_chunks(empty)) == []
    with pytest.raises(ValueError, match="No FASTA records"):
        list(ingest_sequences(empty, method="mmap"))

    small = tmp_path / "tiny.fa"
    small.write_text(">x\nA\n", encoding="utf-8")
    assert list(ingest_sequences(small, method="mmap")) == [
        SequenceRecord(id="x", description="", sequence="A")
    ]


def test_mmap_validation_errors(tmp_path: Path) -> None:
    bad_seq = tmp_path / "bad.fasta"
    bad_seq.write_text(">s1\nACGT123\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid sequence character"):
        list(ingest_sequences(bad_seq, method="mmap"))

    bad_fq = tmp_path / "bad.fastq"
    bad_fq.write_text("@r1\nACGT\n+\nIII\n", encoding="utf-8")
    with pytest.raises(ValueError, match="lengths differ"):
        list(ingest_sequences(bad_fq, method="mmap"))

    incomplete_fq = tmp_path / "incomplete.fastq"
    incomplete_fq.write_text("@r1\nACGT\n+\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Incomplete FASTQ record"):
        list(ingest_sequences(incomplete_fq, method="mmap"))


def test_mmap_resource_cleanup_on_early_close_and_error(tmp_path: Path) -> None:
    fa = tmp_path / "cleanup.fasta"
    fa.write_text(">s1\nACGT\n>s2\nTTTT\n", encoding="utf-8")

    gen = ingest_sequences(fa, method="mmap", chunk_size=4)
    first = next(gen)
    assert first.id == "s1"
    gen.close()
    # On Windows, unlink fails if the mmap or file handle is still open.
    fa.unlink()
    assert not fa.exists()

    bad = tmp_path / "cleanup_err.fasta"
    bad.write_text(">s1\nACGT\n>s2\n1234\n", encoding="utf-8")
    with pytest.raises(ValueError):
        list(ingest_sequences(bad, method="mmap", chunk_size=4))
    bad.unlink()
    assert not bad.exists()


def test_mmap_large_synthetic_file(tmp_path: Path) -> None:
    large = tmp_path / "large.fastq"
    num_records = 2000
    with large.open("w", encoding="utf-8") as handle:
        for idx in range(num_records):
            handle.write(f"@r_{idx}\nACGTACGTACGT\n+\nIIIIIIIIIIII\n")

    records = list(ingest_sequences(large, method="mmap", chunk_size=256))
    assert len(records) == num_records
    assert records[0].id == "r_0"
    assert records[-1].id == f"r_{num_records - 1}"


def test_equivalence_across_streaming_chunked_and_mmap(tmp_path: Path) -> None:
    fa = tmp_path / "equiv.fasta"
    fa.write_text(">s1 a\nACGT\nTGCA\n>s2 b\nGGGGCCCC\n", encoding="utf-8")

    streaming_fa = list(ingest_sequences(fa, method="streaming"))
    chunked_fa = list(ingest_sequences(fa, method="chunked", chunk_size=5))
    mmap_fa = list(ingest_sequences(fa, method="mmap", chunk_size=5))
    assert streaming_fa == chunked_fa == mmap_fa

    fq = tmp_path / "equiv.fastq"
    fq.write_text(
        "@r1 x\nACGTACGT\n+\nIIIIIIII\n@r2 y\nTTTTGGGG\n+\nHHHHHHHH\n",
        encoding="utf-8",
    )
    streaming_fq = list(ingest_sequences(fq, method="streaming"))
    chunked_fq = list(ingest_sequences(fq, method="chunked", chunk_size=7))
    mmap_fq = list(ingest_sequences(fq, method="mmap", chunk_size=7))
    assert streaming_fq == chunked_fq == mmap_fq
