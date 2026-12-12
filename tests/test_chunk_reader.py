"""Tests for chunked and memory-mapped ingestion."""

from pathlib import Path

import pytest

from src.ingestion.chunk_reader import (
    chunk_items,
    iter_binary_chunks,
    iter_mapped_chunks,
)


def test_binary_chunks_reconstruct_input(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"abcdefghij")

    chunks = list(iter_binary_chunks(source, chunk_size=4))

    assert chunks == [b"abcd", b"efgh", b"ij"]
    assert b"".join(chunks) == source.read_bytes()


def test_mapped_chunks_reconstruct_input(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"abcdefghij")

    chunks = list(iter_mapped_chunks(source, chunk_size=4))

    assert chunks == [b"abcd", b"efgh", b"ij"]


def test_empty_files_have_no_chunks(tmp_path: Path) -> None:
    source = tmp_path / "empty.bin"
    source.write_bytes(b"")

    assert list(iter_binary_chunks(source)) == []
    assert list(iter_mapped_chunks(source)) == []


def test_chunk_items_uses_positive_batch_size() -> None:
    assert list(chunk_items(iter(range(5)), 2)) == [[0, 1], [2, 3], [4]]

    with pytest.raises(ValueError, match="positive"):
        list(chunk_items(iter(range(2)), 0))

