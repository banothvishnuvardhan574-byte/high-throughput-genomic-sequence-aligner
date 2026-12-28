"""Benchmark measuring Rich dashboard overhead on the orchestrated pipeline."""

from __future__ import annotations

import tempfile
import tracemalloc
from io import StringIO
from pathlib import Path

from rich.console import Console

from genomic_aligner.dashboard import PipelineDashboard
from genomic_aligner.orchestration import OrchestratedAligner, OrchestrationConfig


def run_benchmark(num_records: int = 200, seq_length: int = 80) -> dict[str, object]:
    """Compare orchestration without dashboard vs with dashboard."""
    pattern = "ACGTACGTAC"
    seq = (pattern * ((seq_length // len(pattern)) + 1))[:seq_length]
    reference = seq

    with tempfile.TemporaryDirectory() as tmpdir:
        fasta = Path(tmpdir) / "dash_bench.fasta"
        with fasta.open("w", encoding="utf-8") as fh:
            for i in range(num_records):
                fh.write(f">r_{i:04d}\n{seq}\n")

        cfg = OrchestrationConfig(
            backend="cpu",
            cpu_workers=4,
            batch_size=32,
            prefetch_batches=2,
            track_memory=True,
        )

        _, m_no_dash = OrchestratedAligner(cfg).align_file(fasta, reference)

        buf = StringIO()
        console = Console(file=buf, width=100, force_terminal=False, color_system=None)
        tracemalloc.start()
        with PipelineDashboard(
            console=console,
            cpu_workers=cfg.cpu_workers,
            total_sequences=num_records,
        ) as dash:
            _, m_with_dash = OrchestratedAligner(cfg).align_file(
                fasta, reference, dashboard=dash
            )
        _, dash_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    overhead_s = m_with_dash.elapsed_seconds - m_no_dash.elapsed_seconds
    return {
        "records": num_records,
        "no_dashboard_s": round(m_no_dash.elapsed_seconds, 4),
        "no_dashboard_rec_s": round(m_no_dash.records_per_second, 2),
        "with_dashboard_s": round(m_with_dash.elapsed_seconds, 4),
        "with_dashboard_rec_s": round(m_with_dash.records_per_second, 2),
        "overhead_s": round(overhead_s, 4),
        "no_dash_peak_kib": round(m_no_dash.peak_memory_kib or 0.0, 2),
        "with_dash_peak_kib": round(dash_peak / 1024.0, 2),
    }


if __name__ == "__main__":
    print(run_benchmark())
