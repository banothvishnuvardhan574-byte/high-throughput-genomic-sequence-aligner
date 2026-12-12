"""Read records from FASTA and FASTQ sequence files."""

from pathlib import Path
from typing import TypedDict

from Bio import SeqIO

from src.parsers.fasta import parse_fasta


class SequenceRecord(TypedDict):
    """A sequence record returned by :func:`read_sequences`."""

    id: str
    sequence: str
    length: int


def read_sequences(file_path: str | Path) -> list[SequenceRecord]:
    """Read FASTA or FASTQ records from a file into memory."""
    path = Path(file_path)
    suffix = path.suffix.lower()
    if suffix in {".fasta", ".fa"}:
        return [
            {
                "id": record["id"],
                "sequence": record["sequence"],
                "length": len(record["sequence"]),
            }
            for record in parse_fasta(path)
        ]
    elif suffix in {".fastq", ".fq"}:
        file_format = "fastq"
    else:
        raise ValueError(f"Unsupported sequence file format: {path.suffix or '(none)'}")

    return [
        {
            "id": record.id,
            "sequence": str(record.seq),
            "length": len(record.seq),
        }
        for record in SeqIO.parse(path, file_format)
    ]
