"""Chunked file reading utilities for incremental sequence ingestion."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from itertools import islice
from pathlib import Path
from typing import TypeVar

T = TypeVar("T")

DEFAULT_CHUNK_SIZE = 65536


def _validate_positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def iter_text_chunks(
    file_path: str | Path,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> Iterator[str]:
    """Yield fixed-size text chunks without loading the full file into memory."""
    _validate_positive_int(chunk_size, "chunk_size")
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Sequence file does not exist: {path}")

    with path.open("r", encoding="utf-8") as handle:
        while chunk := handle.read(chunk_size):
            yield chunk


def iter_lines_streaming(file_path: str | Path) -> Iterator[str]:
    """Yield lines from a file using standard buffered text streaming."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Sequence file does not exist: {path}")

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            yield line.rstrip("\r\n")


def iter_lines_chunked(
    file_path: str | Path,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> Iterator[str]:
    """Yield complete lines from a file read in fixed-size text chunks."""
    buffer = ""
    for chunk in iter_text_chunks(file_path, chunk_size=chunk_size):
        buffer += chunk
        lines = buffer.splitlines(keepends=True)
        if lines and not lines[-1].endswith(("\n", "\r")):
            buffer = lines.pop()
        else:
            buffer = ""
        for line in lines:
            yield line.rstrip("\r\n")

    if buffer:
        yield buffer.rstrip("\r\n")


def chunk_records(items: Iterable[T], batch_size: int) -> Iterator[list[T]]:
    """Group an iterable of records into bounded batches."""
    _validate_positive_int(batch_size, "batch_size")
    iterator = iter(items)
    while batch := list(islice(iterator, batch_size)):
        yield batch
