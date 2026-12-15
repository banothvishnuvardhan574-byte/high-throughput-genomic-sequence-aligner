"""Tests for the ingestion-to-alignment service."""

import pytest

from src.services.alignment_service import align_sequence_records


def test_align_sequence_records_preserves_identifiers() -> None:
    reference = {"id": "reference", "description": "", "sequence": "AACCGG"}
    records = [
        {"id": "read-1", "description": "", "sequence": "AACCGG"},
        {"id": "read-2", "description": "", "sequence": "TT"},
    ]

    alignments = list(align_sequence_records(records, reference))

    assert [result.query_id for result in alignments] == ["read-1", "read-2"]
    assert [result.reference_id for result in alignments] == [
        "reference",
        "reference",
    ]
    assert alignments[0].alignment.score == 12
    assert alignments[1].alignment.score == 0
    assert alignments[0].to_dict()["query_id"] == "read-1"


def test_align_sequence_records_accepts_empty_sequences() -> None:
    reference = {"id": "reference", "description": "", "sequence": ""}
    records = [{"id": "empty", "description": "", "sequence": ""}]

    result = next(align_sequence_records(records, reference))

    assert result.alignment.score == 0
    assert result.alignment.aligned_sequence_1 == ""
    assert result.alignment.aligned_sequence_2 == ""


def test_align_sequence_records_rejects_invalid_sequence() -> None:
    reference = {"id": "reference", "description": "", "sequence": "AACCGG"}
    records = [{"id": "bad", "description": "", "sequence": "ACGTX"}]

    with pytest.raises(ValueError, match="Invalid DNA"):
        list(align_sequence_records(records, reference))
