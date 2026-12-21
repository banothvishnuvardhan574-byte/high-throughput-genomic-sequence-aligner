"""Memory-mapped (mmap) file reading utilities for sequence ingestion."""

from __future__ import annotations

import codecs
import mmap
from collections.abc import Iterator
from pathlib import Path

from genomic_aligner.ingestion.chunk_reader import (
    DEFAULT_CHUNK_SIZE,
    _validate_positive_int,
)


def iter_mmap_chunks(
    file_path: str | Path,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> Iterator[bytes]:
    """Yield fixed-size byte slices from a read-only memory-mapped file."""
    _validate_positive_int(chunk_size, "chunk_size")
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Sequence file does not exist: {path}")

    with path.open("rb") as handle:
        size = handle.seek(0, 2)
        if size == 0:
            return
        handle.seek(0)
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
            for offset in range(0, size, chunk_size):
                yield mapped[offset : offset + chunk_size]


def iter_lines_mmap(
    file_path: str | Path,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> Iterator[str]:
    """Yield complete lines from a memory-mapped file without loading it into RAM."""
    decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
    buffer = ""

    for byte_chunk in iter_mmap_chunks(file_path, chunk_size=chunk_size):
        buffer += decoder.decode(byte_chunk, final=False)
        lines = buffer.splitlines(keepends=True)
        if lines and (
            not lines[-1].endswith(("\n", "\r")) or lines[-1].endswith("\r")
        ):
            buffer = lines.pop()
        else:
            buffer = ""
        for line in lines:
            yield line.rstrip("\r\n")

    buffer += decoder.decode(b"", final=True)
    if buffer:
        yield buffer.rstrip("\r\n")
