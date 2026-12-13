"""Tests for the pure-Python Smith-Waterman aligner."""

import pytest

from src.alignment import ScoringConfig, smith_waterman
from src.alignment.smith_waterman import build_scoring_matrix


def test_identical_sequences_have_maximal_identity() -> None:
    result = smith_waterman("ACGT", "ACGT")

    assert result.score == 8
    assert result.aligned_sequence_1 == "ACGT"
    assert result.aligned_sequence_2 == "ACGT"
    assert result.identity_percentage == 100.0


def test_partial_match_returns_the_best_local_alignment() -> None:
    result = smith_waterman("GGACGTCC", "TTACGTAA")

    assert result.score == 8
    assert result.aligned_sequence_1 == "ACGT"
    assert result.aligned_sequence_2 == "ACGT"


def test_nonmatching_sequences_have_zero_score() -> None:
    result = smith_waterman("AAAA", "TTTT")

    assert result.to_dict() == {
        "score": 0,
        "aligned_sequence_1": "",
        "aligned_sequence_2": "",
        "identity_percentage": 0.0,
    }


@pytest.mark.parametrize(("sequence_1", "sequence_2"), [("", "ACGT"), ("", "")])
def test_empty_sequences_return_empty_alignment(
    sequence_1: str, sequence_2: str
) -> None:
    result = smith_waterman(sequence_1, sequence_2)

    assert result.score == 0
    assert result.aligned_sequence_1 == ""
    assert result.aligned_sequence_2 == ""


def test_invalid_dna_characters_are_rejected() -> None:
    with pytest.raises(ValueError, match="Invalid DNA"):
        smith_waterman("ACGX", "ACGT")


def test_custom_scoring_is_used_by_matrix_and_traceback() -> None:
    scoring = ScoringConfig(match=3, mismatch=-2, gap=-1)

    assert build_scoring_matrix("AC", "AC", scoring)[2][2] == 6
    assert smith_waterman("AC", "AC", scoring).score == 6


def test_scoring_config_rejects_positive_penalties() -> None:
    with pytest.raises(ValueError, match="must not be positive"):
        ScoringConfig(gap=1)
