"""GPU score comparisons against the pure-Python Smith-Waterman baseline."""

import pytest
from numba import cuda

from src.alignment import ScoringConfig, smith_waterman
from src.alignment.gpu_smith_waterman import smith_waterman_gpu_score


@pytest.mark.parametrize(
    ("reference", "query", "expected_score"),
    [
        ("ACGT", "ACGT", 8),
        ("ACGT", "AGGT", 5),
        ("AAAA", "TTTT", 0),
        ("GATTACA", "GATACA", 10),
    ],
)
@pytest.mark.skipif(not cuda.is_available(), reason="Numba CUDA is unavailable")
def test_gpu_score_matches_python_reference(
    reference: str, query: str, expected_score: int
) -> None:
    cpu_score = smith_waterman(reference, query).score

    assert cpu_score == expected_score
    assert smith_waterman_gpu_score(reference, query) == cpu_score


@pytest.mark.skipif(not cuda.is_available(), reason="Numba CUDA is unavailable")
def test_gpu_score_matches_python_with_custom_scoring() -> None:
    scoring = ScoringConfig(match=3, mismatch=-2, gap=-1)

    assert smith_waterman_gpu_score("ACGT", "AGGT", scoring) == smith_waterman(
        "ACGT", "AGGT", scoring
    ).score


@pytest.mark.parametrize(("reference", "query"), [("", "ACGT"), ("ACGT", "")])
def test_empty_input_has_zero_score_without_cuda(
    reference: str, query: str
) -> None:
    assert smith_waterman_gpu_score(reference, query) == 0


def test_invalid_dna_is_rejected_before_cuda_check() -> None:
    with pytest.raises(ValueError, match="Invalid DNA"):
        smith_waterman_gpu_score("ACGX", "ACGT")
