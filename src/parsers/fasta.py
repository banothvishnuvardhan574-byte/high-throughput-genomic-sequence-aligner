"""Memory-efficient FASTA record parsing."""

from collections.abc import Iterator
from pathlib import Path
from typing import TypedDict

from src.ingestion.validator import validate_dna_sequence


class FastaRecord(TypedDict):
    """One FASTA record."""

    id: str
    description: str
    sequence: str


def parse_fasta(file_path: str | Path) -> Iterator[FastaRecord]:
    """Yield FASTA records one at a time without loading the file fully."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"FASTA file does not exist: {path}")

    record_id: str | None = None
    description = ""
    sequence_parts: list[str] = []
    saw_header = False

    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                saw_header = True
                if record_id is not None:
                    yield {
                        "id": record_id,
                        "description": description,
                        "sequence": validate_dna_sequence(
                            "".join(sequence_parts)
                        ),
                    }
                header = line[1:].strip()
                if not header:
                    raise ValueError(
                        f"Empty FASTA header at line {line_number}: {path}"
                    )
                header_parts = header.split(maxsplit=1)
                record_id = header_parts[0]
                description = header_parts[1] if len(header_parts) == 2 else ""
                sequence_parts = []
            else:
                if record_id is None:
                    raise ValueError(
                        f"FASTA sequence found before a header at line "
                        f"{line_number}: {path}"
                    )
                sequence_parts.append("".join(line.split()))

    if not saw_header:
        raise ValueError(f"No FASTA records found in file: {path}")

    if record_id is not None:
        yield {
            "id": record_id,
            "description": description,
            "sequence": validate_dna_sequence("".join(sequence_parts)),
        }
