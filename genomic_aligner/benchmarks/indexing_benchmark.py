"""Benchmark for FM-Index construction, candidate filtering, and end-to-end alignment."""

from __future__ import annotations

import tempfile
import time
import tracemalloc
from pathlib import Path

from genomic_aligner.indexing import CandidateFilter, CandidateFilterConfig, FMIndex
from genomic_aligner.orchestration import OrchestratedAligner, OrchestrationConfig


def run_benchmark(
    ref_length: int = 4000,
    num_queries: int = 100,
    query_length: int = 60,
) -> dict[str, object]:
    """Measure index build time/memory, query search, and end-to-end alignment."""
    # Construct a non-repetitive-enough reference with a known target region.
    bases = "ACGT"
    ref_list = [bases[(i * 7 + i // 4) % 4] for i in range(ref_length)]
    target = "ACGTACGTACGTACGTACGT" * 3
    ref_list[1500 : 1500 + len(target)] = list(target)
    reference = "".join(ref_list)

    tracemalloc.start()
    t0 = time.perf_counter()
    index = FMIndex(reference)
    index_build_s = time.perf_counter() - t0
    _, index_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    cf = CandidateFilter(index, CandidateFilterConfig(seed_length=12, step=6, padding=16))
    query = target[:query_length]

    t0 = time.perf_counter()
    total_candidates = 0
    for _ in range(num_queries):
        total_candidates += len(cf.find_candidates(query))
    search_s = time.perf_counter() - t0

    with tempfile.TemporaryDirectory() as tmpdir:
        fasta = Path(tmpdir) / "queries.fasta"
        with fasta.open("w", encoding="utf-8") as fh:
            for i in range(num_queries):
                fh.write(f">q_{i:04d}\n{query}\n")

        _, m_unindexed = OrchestratedAligner(
            OrchestrationConfig(backend="cpu", cpu_workers=4, batch_size=32, use_index=False)
        ).align_file(fasta, reference)

        _, m_indexed = OrchestratedAligner(
            OrchestrationConfig(
                backend="cpu",
                cpu_workers=4,
                batch_size=32,
                use_index=True,
                candidate_filter_config=CandidateFilterConfig(seed_length=12, step=6, padding=16),
            )
        ).align_file(fasta, reference)

    return {
        "ref_length": ref_length,
        "num_queries": num_queries,
        "query_length": query_length,
        "index_build_s": round(index_build_s, 4),
        "index_peak_kib": round(index_peak_bytes / 1024.0, 2),
        "query_search_s": round(search_s, 4),
        "avg_candidates_per_query": round(total_candidates / num_queries, 2),
        "sw_calls_without_index": num_queries,
        "sw_calls_with_index": total_candidates,
        "unindexed_align_s": round(m_unindexed.elapsed_seconds, 4),
        "indexed_align_s": round(m_indexed.elapsed_seconds, 4),
    }


if __name__ == "__main__":
    print(run_benchmark())
