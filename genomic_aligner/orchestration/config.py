"""Configuration and metrics dataclasses for CPU/GPU orchestration."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from genomic_aligner.alignment.smith_waterman import ScoringConfig
from genomic_aligner.cuda.smith_waterman_cuda import BackendType
from genomic_aligner.indexing.candidate_filter import CandidateFilterConfig
from genomic_aligner.ingestion.chunk_reader import DEFAULT_CHUNK_SIZE
from genomic_aligner.ingestion.fasta_parser import IngestionMethod


def _default_cpu_workers() -> int:
    return max(1, min(4, os.cpu_count() or 1))


@dataclass(frozen=True)
class OrchestrationConfig:
    """Configuration for the orchestrated CPU/GPU alignment pipeline."""

    backend: BackendType = "auto"
    cpu_workers: int = field(default_factory=_default_cpu_workers)
    batch_size: int = 128
    prefetch_batches: int = 2
    method: IngestionMethod = "chunked"
    chunk_size: int = DEFAULT_CHUNK_SIZE
    allow_empty_sequence: bool = False
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    track_memory: bool = False
    use_index: bool = False
    candidate_filter_config: CandidateFilterConfig | None = None

    def __post_init__(self) -> None:
        if self.backend not in {"auto", "cpu", "gpu"}:
            raise ValueError(f"Unsupported backend: {self.backend!r}")
        if self.cpu_workers <= 0:
            raise ValueError("cpu_workers must be positive")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.prefetch_batches <= 0:
            raise ValueError("prefetch_batches must be positive")


@dataclass(frozen=True)
class OrchestrationMetrics:
    """Execution metrics collected during an orchestrated alignment run."""

    total_records: int
    total_batches: int
    backend_used: str
    elapsed_seconds: float
    records_per_second: float
    batch_times_seconds: tuple[float, ...]
    avg_batch_seconds: float
    peak_memory_kib: float | None = None
    fallback_count: int = 0
