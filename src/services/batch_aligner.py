"""High-throughput batch alignment service built on the accelerated SW engine."""

from __future__ import annotations

from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from src.alignment.scoring import ScoringConfig
from src.alignment.smith_waterman_fast import ACTIVE_BACKEND, smith_waterman_fast
from src.ingestion.pipeline import SequenceRecord, iter_sequence_records
from src.ingestion.validator import validate_dna_sequence
from src.services.alignment_service import SequenceAlignment


def _align_single_task(
    task: tuple[str, str, str, str, ScoringConfig],
) -> SequenceAlignment:
    """Worker entrypoint for process-pool alignment (top-level for pickling)."""
    query_id, query_sequence, reference_id, reference_sequence, scoring = task
    alignment = smith_waterman_fast(query_sequence, reference_sequence, scoring)
    return SequenceAlignment(
        query_id=query_id,
        reference_id=reference_id,
        alignment=alignment,
    )


def align_records_batch(
    records: Iterable[SequenceRecord],
    reference: SequenceRecord,
    scoring: ScoringConfig | None = None,
    max_workers: int = 1,
) -> list[SequenceAlignment]:
    """Align multiple records against a reference while preserving input order.

    Uses the accelerated `smith_waterman_fast` backend (Numba when available,
    otherwise NumPy). When `max_workers > 1`, dispatches tasks across a
    `ProcessPoolExecutor` for multi-core CPU parallelism.
    """
    if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
        raise ValueError("max_workers must be a positive integer")

    config = scoring if scoring is not None else ScoringConfig()
    reference_sequence = validate_dna_sequence(
        reference["sequence"], allow_iupac=True, allow_empty=True
    )
    reference_id = reference["id"]

    tasks: list[tuple[str, str, str, str, ScoringConfig]] = []
    for record in records:
        query_sequence = validate_dna_sequence(
            record["sequence"], allow_iupac=True, allow_empty=True
        )
        tasks.append((record["id"], query_sequence, reference_id, reference_sequence, config))

    if not tasks:
        return []

    if max_workers == 1 or len(tasks) == 1:
        return [_align_single_task(task) for task in tasks]

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        return list(executor.map(_align_single_task, tasks))


def align_file_batch(
    file_path: str | Path,
    reference: SequenceRecord,
    scoring: ScoringConfig | None = None,
    max_workers: int = 1,
) -> list[SequenceAlignment]:
    """Ingest a FASTA or FASTQ file and align all records in batch mode."""
    return align_records_batch(
        iter_sequence_records(file_path),
        reference,
        scoring=scoring,
        max_workers=max_workers,
    )


def get_active_backend() -> str:
    """Return the active accelerated backend name ('numba' or 'numpy')."""
    return ACTIVE_BACKEND
