"""Tests for IUPAC ambiguity-aware and FASTQ quality-aware alignment scoring."""

import pytest

from src.alignment.advanced_scoring import (
    phred_char_to_score,
    quality_weight,
    score_base_pair,
    smith_waterman_advanced,
)
from src.alignment.scoring import ScoringConfig


def test_phred_char_conversion_and_validation() -> None:
    assert phred_char_to_score("!") == 0
    assert phred_char_to_score("I") == 40
    assert quality_weight("I") == pytest.approx(1.0)
    assert quality_weight("!") == pytest.approx(0.0)
    assert quality_weight(None) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        phred_char_to_score(" ")
    with pytest.raises(ValueError):
        phred_char_to_score("II")


def test_iupac_ambiguity_scoring_distinguishes_compatible_and_mismatch() -> None:
    cfg = ScoringConfig(match=2, mismatch=-1, gap=-2)
    assert score_base_pair("A", "A", cfg, use_iupac=True) == pytest.approx(2.0)
    assert score_base_pair("R", "A", cfg, use_iupac=True) == pytest.approx(1.0)
    assert score_base_pair("R", "C", cfg, use_iupac=True) == pytest.approx(-1.0)
    assert score_base_pair("N", "G", cfg, use_iupac=True) == pytest.approx(0.5)
    assert score_base_pair("R", "A", cfg, use_iupac=False) == pytest.approx(-1.0)


def test_quality_weighting_reduces_low_confidence_score() -> None:
    high_q = smith_waterman_advanced("ACGT", "ACGT", quality_1="IIII", quality_2="IIII")
    low_q = smith_waterman_advanced("ACGT", "ACGT", quality_1="++++", quality_2="IIII")
    assert high_q.score == 8
    assert low_q.score < high_q.score


def test_advanced_alignment_validates_lengths_and_empty_inputs() -> None:
    empty = smith_waterman_advanced("", "ACGT")
    assert empty.score == 0
    assert empty.aligned_sequence_1 == ""
    with pytest.raises(ValueError):
        smith_waterman_advanced("ACGT", "ACGT", quality_1="II")
    with pytest.raises(ValueError):
        smith_waterman_advanced("ACGT", "ACGT", quality_2="II")


def test_advanced_alignment_iupac_matches_ambiguous_motif() -> None:
    res = smith_waterman_advanced("ARGCT", "AAGCT", use_iupac=True)
    assert res.aligned_sequence_1 == "ARGCT"
    assert res.aligned_sequence_2 == "AAGCT"
    assert res.score > 0
