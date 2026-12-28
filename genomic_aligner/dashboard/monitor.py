"""Live Rich terminal dashboard controller."""

from __future__ import annotations

from typing import Any

from rich.console import Console
from rich.live import Live

from genomic_aligner.cuda.device import get_cuda_device_info, is_cuda_available
from genomic_aligner.dashboard.renderer import build_dashboard_renderable
from genomic_aligner.dashboard.state import DashboardState


class PipelineDashboard:
    """Context manager managing a Rich Live display for alignment orchestration."""

    def __init__(
        self,
        *,
        console: Console | None = None,
        refresh_per_second: float = 4.0,
        cpu_workers: int = 1,
        indexing_enabled: bool = False,
        total_sequences: int | None = None,
    ) -> None:
        self.console = console if console is not None else Console(stderr=True)
        self.refresh_per_second = refresh_per_second

        cuda_ok = is_cuda_available()
        dev_info = get_cuda_device_info() if cuda_ok else None
        self.state = DashboardState(
            total_sequences=total_sequences,
            cpu_workers=cpu_workers,
            indexing_enabled=indexing_enabled,
            cuda_available=cuda_ok,
            gpu_name=dev_info.name if dev_info is not None else "Unavailable",
            gpu_backend_status="Ready" if cuda_ok else "Unavailable",
            gpu_memory_total_bytes=dev_info.total_memory_bytes if dev_info is not None else None,
        )
        self._live: Live | None = None

    def refresh(self) -> None:
        """Refresh the live display if active."""
        if self._live is not None:
            self._live.update(build_dashboard_renderable(self.state), refresh=True)

    def __enter__(self) -> PipelineDashboard:
        self._live = Live(
            build_dashboard_renderable(self.state),
            console=self.console,
            refresh_per_second=self.refresh_per_second,
            transient=False,
        )
        self._live.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if exc_type is not None:
            self.state.set_stage("Failed")
            self.state.add_event(f"ERROR: {exc_val}")
        else:
            self.state.set_stage("Complete")
        if self._live is not None:
            self._live.update(build_dashboard_renderable(self.state), refresh=True)
            self._live.__exit__(exc_type, exc_val, exc_tb)
            self._live = None
