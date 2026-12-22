"""Tests for the Smith-Waterman backend comparison benchmark."""

import pytest

from src.benchmark.compare_alignment import compare_backends, generate_dna_sequence


def test_generate_dna_sequence_exact_length() -> None:
    seq = generate_dna_sequence(25)
    assert len(seq) == 25
    assert set(seq).issubset({"A", "C", "G", "T"})


def test_generate_dna_sequence_rejects_invalid_length() -> None:
    with pytest.raises(ValueError):
        generate_dna_sequence(0)
    with pytest.raises(ValueError):
        generate_dna_sequence(True)


def test_compare_backends_returns_verified_metrics() -> None:
    rows = compare_backends(lengths=(20, 40), iterations=2)
    assert len(rows) == 2
    for row in rows:
        assert row["exact_match"] is True
        assert row["ref_ms"] >= 0
        assert row["fast_ms"] >= 0
        assert row["ref_peak_mib"] >= 0
        assert row["fast_peak_mib"] >= 0


def test_compare_backends_rejects_invalid_iterations() -> None:
    with pytest.raises(ValueError):
        compare_backends(lengths=(10,), iterations=0)
