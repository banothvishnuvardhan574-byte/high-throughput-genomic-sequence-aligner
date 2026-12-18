"""Unit tests for pure-Python Smith-Waterman baseline."""

import pytest

from genomic_aligner.alignment.smith_waterman import (
    ScoringConfig,
    build_scoring_matrix,
    smith_waterman,
    traceback_alignment,
)


def _rescore_alignment(
    aligned1: str, aligned2: str, match: int, mismatch: int, gap: int
) -> int:
    score = 0
    for a, b in zip(aligned1, aligned2):
        if a == "-" or b == "-":
            score += gap
        elif a == b:
            score += match
        else:
            score += mismatch
    return score


def test_exact_match() -> None:
    res = smith_waterman("ACGTACGT", "ACGTACGT")
    assert res.score == 16
    assert res.aligned_seq1 == "ACGTACGT"
    assert res.aligned_seq2 == "ACGTACGT"
    assert (res.start1, res.end1) == (0, 8)
    assert (res.start2, res.end2) == (0, 8)


def test_partial_local_match() -> None:
    res = smith_waterman("TTTTACGTGGGG", "AAAACGTCCC")
    assert res.aligned_seq1 == "ACGT"
    assert res.aligned_seq2 == "ACGT"
    assert res.score == 8
    assert (res.start1, res.end1) == (4, 8)
    assert (res.start2, res.end2) == (3, 7)


def test_mismatch_handling() -> None:
    res = smith_waterman("ACGT", "AGGT", match=2, mismatch=-1, gap=-2)
    assert res.aligned_seq1 == "ACGT"
    assert res.aligned_seq2 == "AGGT"
    assert res.score == 5
    assert _rescore_alignment(res.aligned_seq1, res.aligned_seq2, 2, -1, -2) == res.score


def test_insertion_and_deletion() -> None:
    res = smith_waterman("ACGTAC", "ACGAC", match=2, mismatch=-1, gap=-2)
    assert res.score == _rescore_alignment(res.aligned_seq1, res.aligned_seq2, 2, -1, -2)
    assert "-" in res.aligned_seq2
    assert res.score == 8


def test_empty_sequences() -> None:
    for s1, s2 in [("", ""), ("ACGT", ""), ("", "ACGT")]:
        res = smith_waterman(s1, s2)
        assert res.score == 0
        assert res.aligned_seq1 == ""
        assert res.aligned_seq2 == ""
        assert (res.start1, res.end1, res.start2, res.end2) == (0, 0, 0, 0)


def test_custom_scoring_configurations() -> None:
    res = smith_waterman("GATTACA", "GCATGCU", match=3, mismatch=-2, gap=-1)
    assert res.score == _rescore_alignment(res.aligned_seq1, res.aligned_seq2, 3, -2, -1)
    assert res.score > 0


def test_dp_matrix_and_traceback_consistency() -> None:
    cfg = ScoringConfig(match=2, mismatch=-1, gap=-2)
    s1, s2 = "TGTTACGG", "GGTTGACTA"
    matrix = build_scoring_matrix(s1, s2, cfg)
    max_in_matrix = max(max(row) for row in matrix)
    res = traceback_alignment(s1, s2, matrix, cfg)
    assert res.score == max_in_matrix
    assert _rescore_alignment(res.aligned_seq1, res.aligned_seq2, 2, -1, -2) == res.score


def test_invalid_inputs() -> None:
    with pytest.raises(TypeError):
        smith_waterman(None, "ACGT")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        smith_waterman("ACGT", 123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        smith_waterman("ACGT123", "ACGT")
    with pytest.raises(ValueError):
        smith_waterman("ACGT", "AC GT")
    with pytest.raises(ValueError):
        ScoringConfig(match=0)
    with pytest.raises(ValueError):
        ScoringConfig(mismatch=1)
    with pytest.raises(ValueError):
        ScoringConfig(gap=0)
    with pytest.raises(ValueError):
        traceback_alignment("AC", "AC", [[0, 0]])
