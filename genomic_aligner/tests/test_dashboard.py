"""Tests for the Rich live terminal dashboard and orchestration/CLI integration."""

from __future__ import annotations

from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from genomic_aligner.cuda import is_cuda_available
from genomic_aligner.dashboard import (
    DashboardState,
    PipelineDashboard,
    build_dashboard_renderable,
)
from genomic_aligner.indexing import CandidateFilterConfig
from genomic_aligner.orchestration import OrchestratedAligner, OrchestrationConfig


def _render_to_text(state: DashboardState, width: int = 100) -> str:
    buf = StringIO()
    console = Console(file=buf, width=width, force_terminal=False, color_system=None)
    console.print(build_dashboard_renderable(state))
    return buf.getvalue()


def test_dashboard_state_and_rendering_across_widths() -> None:
    state = DashboardState(total_sequences=100, cpu_workers=4, indexing_enabled=True)
    state.set_stage("Aligning")
    state.record_batch(batch_records=25, batch_seconds=0.5, used_gpu=False)
    state.add_event("Built FM-Index in 0.0100s")

    for width in (60, 100, 140):
        out = _render_to_text(state, width=width)
        assert "Progress & Throughput" in out
        assert "25 / 100" in out
        assert "CPU Monitoring" in out
        assert "GPU Monitoring" in out
        assert "Indexing Statistics" in out
        assert "Built FM-Index" in out


def test_dashboard_handles_gpu_unavailable_gracefully(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "genomic_aligner.dashboard.monitor.is_cuda_available",
        lambda: False,
    )
    buf = StringIO()
    console = Console(file=buf, width=100, force_terminal=False, color_system=None)
    with PipelineDashboard(console=console, cpu_workers=2) as dash:
        assert dash.state.cuda_available is False
        assert dash.state.gpu_name == "Unavailable"
        dash.refresh()
    out = buf.getvalue()
    assert "Unavailable" in out
    assert "Complete" in out


def test_dashboard_with_orchestrated_cpu_and_indexed_execution(tmp_path: Path) -> None:
    fasta = tmp_path / "reads.fasta"
    fasta.write_text(">r1\nACGTACGTACGT\n>r2\nACGTACGTACGT\n", encoding="utf-8")
    ref = "TTTT" * 10 + "ACGTACGTACGT" + "GGGG" * 10

    buf = StringIO()
    console = Console(file=buf, width=100, force_terminal=False, color_system=None)
    cfg = OrchestrationConfig(
        backend="cpu",
        cpu_workers=2,
        batch_size=1,
        use_index=True,
        candidate_filter_config=CandidateFilterConfig(seed_length=8, step=4, padding=4),
    )
    with PipelineDashboard(
        console=console,
        cpu_workers=cfg.cpu_workers,
        indexing_enabled=cfg.use_index,
        total_sequences=2,
    ) as dash:
        results, metrics = OrchestratedAligner(cfg).align_file(fasta, ref, dashboard=dash)

    assert len(results) == 2
    assert metrics.total_records == 2
    assert dash.state.processed_sequences == 2
    assert dash.state.stage == "Complete"
    assert dash.state.sw_calls_executed == 2


@pytest.mark.skipif(not is_cuda_available(), reason="CUDA unavailable")
def test_dashboard_with_orchestrated_gpu_execution(tmp_path: Path) -> None:
    fasta = tmp_path / "gpu_reads.fasta"
    fasta.write_text(">r1\nACGTACGT\n>r2\nTTACGTAA\n", encoding="utf-8")

    buf = StringIO()
    console = Console(file=buf, width=100, force_terminal=False, color_system=None)
    cfg = OrchestrationConfig(backend="gpu", batch_size=2)
    with PipelineDashboard(console=console, total_sequences=2) as dash:
        results, _ = OrchestratedAligner(cfg).align_file(fasta, "ACGTACGT", dashboard=dash)

    assert len(results) == 2
    assert dash.state.gpu_batches_completed == 1
    assert dash.state.cuda_available is True


def test_dashboard_records_error_on_empty_input(tmp_path: Path) -> None:
    empty_fasta = tmp_path / "empty.fasta"
    empty_fasta.write_text("", encoding="utf-8")

    buf = StringIO()
    console = Console(file=buf, width=100, force_terminal=False, color_system=None)
    with pytest.raises(ValueError, match="No FASTA records found"):
        with PipelineDashboard(console=console) as dash:
            OrchestratedAligner(OrchestrationConfig(backend="cpu")).align_file(
                empty_fasta, "ACGTACGT", dashboard=dash
            )
    assert dash.state.stage == "Failed"
    assert any("ERROR:" in e for e in dash.state.events)


def test_cli_with_dashboard_flag(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from main import main

    fasta = tmp_path / "cli.fasta"
    fasta.write_text(">r1\nACGTACGT\n", encoding="utf-8")
    exit_code = main(
        [
            "--input",
            str(fasta),
            "--reference",
            "ACGTACGT",
            "--backend",
            "cpu",
            "--orchestrate",
            "--dashboard",
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    assert '"record_id": "r1"' in captured.out
