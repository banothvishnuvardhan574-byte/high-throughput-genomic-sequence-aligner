"""Scoring configuration for DNA sequence alignment."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ScoringConfig:
    """Substitution and gap scores used by an alignment algorithm."""

    match: int = 2
    mismatch: int = -1
    gap: int = -2

    def __post_init__(self) -> None:
        scores = (self.match, self.mismatch, self.gap)
        if any(isinstance(score, bool) or not isinstance(score, int) for score in scores):
            raise TypeError("Alignment scores must be integers")
        if self.match <= 0:
            raise ValueError("Match score must be positive")
        if self.mismatch > 0 or self.gap > 0:
            raise ValueError("Mismatch and gap scores must not be positive")
