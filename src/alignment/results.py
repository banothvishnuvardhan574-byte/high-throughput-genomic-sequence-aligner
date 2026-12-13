"""Structured results for local sequence alignment."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AlignmentResult:
    """Best local alignment and its score."""

    score: int
    aligned_sequence_1: str
    aligned_sequence_2: str

    def __post_init__(self) -> None:
        if len(self.aligned_sequence_1) != len(self.aligned_sequence_2):
            raise ValueError("Aligned sequences must have equal lengths")

    @property
    def identity_percentage(self) -> float:
        """Return the percentage of aligned positions containing a match."""
        if not self.aligned_sequence_1:
            return 0.0
        matches = sum(
            base_1 == base_2
            for base_1, base_2 in zip(
                self.aligned_sequence_1, self.aligned_sequence_2
            )
        )
        return matches / len(self.aligned_sequence_1) * 100

    def to_dict(self) -> dict[str, int | float | str]:
        """Return the result as a JSON-friendly dictionary."""
        return {
            "score": self.score,
            "aligned_sequence_1": self.aligned_sequence_1,
            "aligned_sequence_2": self.aligned_sequence_2,
            "identity_percentage": self.identity_percentage,
        }
