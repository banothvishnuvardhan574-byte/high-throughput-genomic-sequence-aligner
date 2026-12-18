"""Tests verifying Numba-accelerated Smith-Waterman matches pure-Python reference."""

import pytest

from src.alignment.scoring import ScoringConfig
from src.alignment.smith_waterman import smith_waterman
from src.alignment.smith_waterman_fast import smith_waterman_fast


@pytest.mark.parametrize(
    ("seq_1", "seq_2"),
    [
        ("ACGTACGT", "ACGTACGT"),
        ("ACGTACGT", "TTGTACGA"),
        ("GATTACA", "GCATGCU".replace("U", "T")),
        ("AAAACCCCGGGGTTTT", "CCCGGGGTT"),
        ("ACGT", "NNNN"),
        ("", "ACGT"),
        ("ACGT", ""),
        ("", ""),
        ("acgtnry", "ACGTRYS"),
    ],
)
def test_fast_matches_reference_default_scoring(seq_1: str, seq_2: str) -> None:
    expected = smith_waterman(seq_1, seq_2)
    actual = smith_waterman_fast(seq_1, seq_2)
    assert actual == expected
    assert actual.identity_percentage == pytest.approx(expected.identity_percentage)


@pytest.mark.parametrize(
    "scoring",
    [
        ScoringConfig(match=3, mismatch=-2, gap=-1),
        ScoringConfig(match=1, mismatch=-1, gap=-3),
        ScoringConfig(match=5, mismatch=-4, gap=-4),
    ],
)
def test_fast_matches_reference_custom_scoring(scoring: ScoringConfig) -> None:
    seq_1 = "ACGTAGCTAAGGCCT"
    seq_2 = "TTACGTGCTAAGCC"
    assert smith_waterman_fast(seq_1, seq_2, scoring) == smith_waterman(
        seq_1, seq_2, scoring
    )


def test_fast_rejects_invalid_dna_characters() -> None:
    with pytest.raises(ValueError):
        smith_waterman_fast("ACGT123", "ACGT")
