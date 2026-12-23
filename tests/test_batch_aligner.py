"""Tests for the accelerated batch alignment service."""

from pathlib import Path

import pytest

from src.alignment.scoring import ScoringConfig
from src.services.alignment_service import align_sequence_records
from src.services.batch_aligner import (
    align_file_batch,
    align_records_batch,
    get_active_backend,
)


def _reference() -> dict[str, str]:
    return {
        "id": "ref_1",
        "description": "synthetic reference",
        "sequence": "ATGCGTACGTAGCTAGCTAG",
    }


def _sample_records() -> list[dict[str, str]]:
    return [
        {"id": "q1", "description": "", "sequence": "ATGCGTACGTAGCTAGCTAG"},
        {"id": "q2", "description": "", "sequence": "TTACGTAGCTAGCCA"},
        {"id": "q3", "description": "", "sequence": ""},
    ]


def test_batch_align_matches_reference_service_single_worker() -> None:
    ref = _reference()
    records = _sample_records()
    expected = list(align_sequence_records(records, ref))
    actual = align_records_batch(records, ref, max_workers=1)
    assert actual == expected


def test_batch_align_preserves_order_with_multiple_workers() -> None:
    ref = _reference()
    records = _sample_records()
    expected = list(align_sequence_records(records, ref))
    actual = align_records_batch(records, ref, max_workers=2)
    assert [item.query_id for item in actual] == ["q1", "q2", "q3"]
    assert actual == expected


def test_batch_align_empty_records_returns_empty_list() -> None:
    assert align_records_batch([], _reference()) == []


def test_batch_align_custom_scoring_and_invalid_workers() -> None:
    scoring = ScoringConfig(match=3, mismatch=-2, gap=-1)
    results = align_records_batch(_sample_records()[:1], _reference(), scoring=scoring)
    assert len(results) == 1
    assert results[0].alignment.score == 60

    with pytest.raises(ValueError):
        align_records_batch(_sample_records(), _reference(), max_workers=0)
    with pytest.raises(ValueError):
        align_records_batch(_sample_records(), _reference(), max_workers=True)


def test_batch_align_fasta_file_end_to_end() -> None:
    sample_fasta = Path("data/sample.fasta")
    if not sample_fasta.exists():
        pytest.skip("data/sample.fasta not present")
    results = align_file_batch(sample_fasta, _reference(), max_workers=1)
    assert len(results) > 0
    assert all(item.reference_id == "ref_1" for item in results)
    assert get_active_backend() in {"numba", "numpy"}
