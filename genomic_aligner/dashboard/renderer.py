"""Rich layout renderer for the live genomic alignment dashboard."""

from __future__ import annotations

from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from genomic_aligner.dashboard.state import DashboardState


def build_dashboard_renderable(state: DashboardState) -> Group:
    """Build a responsive Rich renderable from a DashboardState snapshot."""
    snap = state.snapshot()

    header = Panel(
        Text(
            "High-Throughput Genomic Sequence Aligner — Pipeline Monitor",
            style="bold cyan",
            justify="center",
        ),
        border_style="cyan",
    )

    # Progress & Throughput table
    prog_table = Table.grid(expand=True, padding=(0, 2))
    prog_table.add_column(style="bold")
    prog_table.add_column()
    prog_table.add_column(style="bold")
    prog_table.add_column()

    total_str = str(snap.total_sequences) if snap.total_sequences is not None else "Streaming"
    if snap.total_sequences and snap.total_sequences > 0:
        pct = min(100.0, (snap.processed_sequences / snap.total_sequences) * 100.0)
        rem = max(0, snap.total_sequences - snap.processed_sequences)
        eta = (
            f"{rem / snap.records_per_second:.1f}s"
            if snap.records_per_second > 0
            else "—"
        )
        pct_str = f"{pct:.1f}% (rem: {rem}, ETA: {eta})"
    else:
        pct_str = "N/A"

    prog_table.add_row("Stage:", snap.stage, "Elapsed:", f"{snap.elapsed_seconds:.2f}s")
    prog_table.add_row(
        "Processed:",
        f"{snap.processed_sequences} / {total_str}",
        "Progress:",
        pct_str,
    )
    prog_table.add_row(
        "Avg Throughput:",
        f"{snap.records_per_second:.2f} rec/s",
        "Current:",
        f"{snap.current_throughput:.2f} rec/s (batch: {snap.last_batch_seconds:.3f}s)",
    )
    progress_panel = Panel(prog_table, title="Progress & Throughput", border_style="green")

    # CPU & GPU side-by-side
    hw_table = Table.grid(expand=True, padding=(0, 2))
    hw_table.add_column(ratio=1)
    hw_table.add_column(ratio=1)

    cpu_info = Table.grid(padding=(0, 1))
    cpu_info.add_row("Workers:", str(snap.cpu_workers))
    cpu_info.add_row("Status:", snap.cpu_backend_status)
    cpu_info.add_row("Tasks:", str(snap.cpu_tasks_completed))
    cpu_info.add_row("CPU Time:", f"{snap.cpu_processing_seconds:.3f}s")

    gpu_info = Table.grid(padding=(0, 1))
    gpu_info.add_row("CUDA:", "Available" if snap.cuda_available else "Unavailable")
    gpu_info.add_row("Device:", snap.gpu_name)
    gpu_info.add_row("Status:", snap.gpu_backend_status)
    gpu_info.add_row(
        "Batches / Time:",
        f"{snap.gpu_batches_completed} / {snap.gpu_processing_seconds:.3f}s",
    )
    if snap.gpu_memory_total_bytes is not None:
        gpu_info.add_row(
            "VRAM Total:",
            f"{snap.gpu_memory_total_bytes / (1024 ** 3):.2f} GiB",
        )
    gpu_info.add_row("CPU Fallbacks:", str(snap.cpu_fallback_count))

    hw_table.add_row(
        Panel(cpu_info, title="CPU Monitoring", border_style="blue"),
        Panel(gpu_info, title="GPU Monitoring", border_style="magenta"),
    )

    # Indexing panel
    idx_table = Table.grid(expand=True, padding=(0, 2))
    idx_table.add_column(style="bold")
    idx_table.add_column()
    idx_table.add_column(style="bold")
    idx_table.add_column()
    idx_table.add_row(
        "Indexing:",
        "Enabled" if snap.indexing_enabled else "Disabled",
        "Build Time:",
        f"{snap.index_build_seconds:.4f}s",
    )
    idx_table.add_row(
        "Candidates:",
        str(snap.candidates_generated),
        "SW Calls:",
        str(snap.sw_calls_executed),
    )
    index_panel = Panel(idx_table, title="Indexing Statistics", border_style="yellow")

    # Events / Errors panel
    event_lines = list(snap.events) if snap.events else ["No warnings or errors."]
    events_panel = Panel(
        "\n".join(event_lines),
        title="Activity, Warnings & Errors",
        border_style="red" if any("ERROR" in e or "WARNING" in e for e in event_lines) else "white",
    )

    return Group(header, progress_panel, hw_table, index_panel, events_panel)
