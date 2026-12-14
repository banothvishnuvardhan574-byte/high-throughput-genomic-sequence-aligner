"""Chunked and memory-mapped file reading utilities."""

import mmap
from collections.abc import Iterable, Iterator
from itertools import islice
from pathlib import Path
from typing import TypeVar


T = TypeVar("T")


def iter_binary_chunks(
    file_path: str | Path,
    chunk_size: int = 1024 * 1024,
) -> Iterator[bytes]:
    """Yield fixed-size binary chunks without retaining the full file."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")

    path = Path(file_path)
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            yield chunk


def iter_mapped_chunks(
    file_path: str | Path,
    chunk_size: int = 1024 * 1024,
) -> Iterator[bytes]:
    """Yield chunks from a read-only memory-mapped file."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")

    path = Path(file_path)
    with path.open("rb") as handle:
        if handle.seek(0, 2) == 0:
            return
        handle.seek(0)
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
            for offset in range(0, len(mapped), chunk_size):
                yield mapped[offset : offset + chunk_size]


def chunk_items(items: Iterable[T], batch_size: int) -> Iterator[list[T]]:
    """Group an item iterable into bounded batches."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise TypeError("batch_size must be an integer")
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")

    iterator = iter(items)
    while batch := list(islice(iterator, batch_size)):
        yield batch
