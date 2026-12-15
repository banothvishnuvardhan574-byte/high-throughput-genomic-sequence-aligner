"""Services connecting genomic sequence ingestion with local alignment."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from src.alignment import ScoringConfig, smith_waterman
from src.alignment.results import AlignmentResult
from src.ingestion.pipeline import SequenceRecord, iter_sequence_records
from src.ingestion.validator import validate_dna_sequence


@dataclass(frozen=True)
class SequenceAlignment:
    """Alignment result associated with its query and reference identifiers."""

    query_id: str
    reference_id: str
    alignment: AlignmentResult

    def to_dict(self) -> dict[str, int | float | str]:
        """Return the identifiers and alignment in a JSON-friendly shape."""
        return {
            "query_id": self.query_id,
            "reference_id": self.reference_id,
            **self.alignment.to_dict(),
        }


def align_sequence_records(
    records: Iterable[SequenceRecord],
    reference: SequenceRecord,
    scoring: ScoringConfig | None = None,
) -> Iterator[SequenceAlignment]:
    """Align each record to a reference while preserving record identifiers."""
    reference_sequence = validate_dna_sequence(
        reference["sequence"], allow_empty=True
    )
    reference_id = reference["id"]
    for record in records:
        query_sequence = validate_dna_sequence(
            record["sequence"], allow_empty=True
        )
        yield SequenceAlignment(
            query_id=record["id"],
            reference_id=reference_id,
            alignment=smith_waterman(query_sequence, reference_sequence, scoring),
        )


def align_sequence_file(
    file_path: str | Path,
    reference: SequenceRecord,
    scoring: ScoringConfig | None = None,
) -> Iterator[SequenceAlignment]:
    """Ingest and align every record in a FASTA or FASTQ file."""
    return align_sequence_records(
        iter_sequence_records(file_path),
        reference,
        scoring,
    )
