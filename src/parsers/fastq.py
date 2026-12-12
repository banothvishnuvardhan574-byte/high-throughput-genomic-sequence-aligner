"""Memory-efficient FASTQ record parsing."""

from collections.abc import Iterator
from pathlib import Path
from typing import TypedDict


class FastqRecord(TypedDict):
    """One FASTQ record with identifier, sequence, separator, and quality."""

    id: str
    description: str
    sequence: str
    quality: str


def parse_fastq(file_path: str | Path) -> Iterator[FastqRecord]:
    """Yield FASTQ records while validating the four-line record structure."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"FASTQ file does not exist: {path}")

    with path.open("r", encoding="utf-8") as handle:
        record_number = 0
        while True:
            header = handle.readline()
            if not header:
                break

            record_number += 1
            sequence = handle.readline()
            separator = handle.readline()
            quality = handle.readline()

            if not sequence or not separator or not quality:
                raise ValueError(
                    f"Incomplete FASTQ record {record_number}: {path}"
                )

            header = header.rstrip("\r\n")
            sequence = sequence.rstrip("\r\n")
            separator = separator.rstrip("\r\n")
            quality = quality.rstrip("\r\n")

            if not header.startswith("@"):
                raise ValueError(
                    f"FASTQ record {record_number} must start with '@': {path}"
                )
            if not separator.startswith("+"):
                raise ValueError(
                    f"FASTQ record {record_number} separator must start "
                    f"with '+': {path}"
                )

            header_text = header[1:].strip()
            if not header_text:
                raise ValueError(
                    f"Empty FASTQ header in record {record_number}: {path}"
                )
            header_parts = header_text.split(maxsplit=1)

            sequence = "".join(sequence.split()).upper()
            if len(sequence) != len(quality):
                raise ValueError(
                    f"FASTQ sequence and quality lengths differ in record "
                    f"{record_number}: {len(sequence)} != {len(quality)}"
                )

            yield {
                "id": header_parts[0],
                "description": (
                    header_parts[1] if len(header_parts) == 2 else ""
                ),
                "sequence": sequence,
                "quality": quality,
            }
