"""Thread-safe state container for the live terminal dashboard."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field


@dataclass
class DashboardState:
    """Real-time pipeline metrics and status for Rich dashboard rendering."""

    total_sequences: int | None = None
    processed_sequences: int = 0
    stage: str = "Initializing"
    start_time: float = field(default_factory=time.perf_counter)
    elapsed_seconds: float = 0.0

    # Throughput
    records_per_second: float = 0.0
    current_throughput: float = 0.0
    last_batch_seconds: float = 0.0
    recent_batch_times: deque[float] = field(default_factory=lambda: deque(maxlen=10))

    # CPU monitoring
    cpu_workers: int = 1
    cpu_backend_status: str = "Idle"
    cpu_tasks_completed: int = 0
    cpu_processing_seconds: float = 0.0

    # GPU monitoring
    gpu_name: str = "Unavailable"
    cuda_available: bool = False
    gpu_backend_status: str = "Unavailable"
    gpu_batches_completed: int = 0
    gpu_processing_seconds: float = 0.0
    gpu_memory_total_bytes: int | None = None
    cpu_fallback_count: int = 0

    # Indexing statistics
    indexing_enabled: bool = False
    index_build_seconds: float = 0.0
    index_search_seconds: float = 0.0
    candidates_generated: int = 0
    sw_calls_executed: int = 0

    # Errors, warnings, and recent events
    events: deque[str] = field(default_factory=lambda: deque(maxlen=12))
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add_event(self, message: str) -> None:
        """Append a timestamped event/warning/error message."""
        with self._lock:
            self.elapsed_seconds = time.perf_counter() - self.start_time
            self.events.append(f"[{self.elapsed_seconds:6.2f}s] {message}")

    def set_stage(self, stage: str) -> None:
        """Update the current pipeline stage."""
        with self._lock:
            self.stage = stage
            self.elapsed_seconds = time.perf_counter() - self.start_time

    def record_batch(
        self,
        *,
        batch_records: int,
        batch_seconds: float,
        used_gpu: bool,
        fallback: bool = False,
    ) -> None:
        """Record completion of one batch of alignments."""
        with self._lock:
            self.processed_sequences += batch_records
            self.elapsed_seconds = time.perf_counter() - self.start_time
            self.last_batch_seconds = batch_seconds
            self.recent_batch_times.append(batch_seconds)
            self.records_per_second = (
                self.processed_sequences / self.elapsed_seconds
                if self.elapsed_seconds > 0
                else 0.0
            )
            self.current_throughput = (
                batch_records / batch_seconds if batch_seconds > 0 else 0.0
            )
            if used_gpu:
                self.gpu_batches_completed += 1
                self.gpu_processing_seconds += batch_seconds
                self.gpu_backend_status = "Active"
            else:
                self.cpu_tasks_completed += batch_records
                self.cpu_processing_seconds += batch_seconds
                self.cpu_backend_status = "Active"
            if fallback:
                self.cpu_fallback_count += 1
                self.events.append(
                    f"[{self.elapsed_seconds:6.2f}s] WARNING: GPU batch failed; fell back to CPU"
                )

    def snapshot(self) -> DashboardState:
        """Return a shallow, lock-safe copy of the current state for rendering."""
        with self._lock:
            return DashboardState(
                total_sequences=self.total_sequences,
                processed_sequences=self.processed_sequences,
                stage=self.stage,
                start_time=self.start_time,
                elapsed_seconds=time.perf_counter() - self.start_time
                if self.stage not in {"Complete", "Failed"}
                else self.elapsed_seconds,
                records_per_second=self.records_per_second,
                current_throughput=self.current_throughput,
                last_batch_seconds=self.last_batch_seconds,
                recent_batch_times=deque(self.recent_batch_times, maxlen=10),
                cpu_workers=self.cpu_workers,
                cpu_backend_status=self.cpu_backend_status,
                cpu_tasks_completed=self.cpu_tasks_completed,
                cpu_processing_seconds=self.cpu_processing_seconds,
                gpu_name=self.gpu_name,
                cuda_available=self.cuda_available,
                gpu_backend_status=self.gpu_backend_status,
                gpu_batches_completed=self.gpu_batches_completed,
                gpu_processing_seconds=self.gpu_processing_seconds,
                gpu_memory_total_bytes=self.gpu_memory_total_bytes,
                cpu_fallback_count=self.cpu_fallback_count,
                indexing_enabled=self.indexing_enabled,
                index_build_seconds=self.index_build_seconds,
                index_search_seconds=self.index_search_seconds,
                candidates_generated=self.candidates_generated,
                sw_calls_executed=self.sw_calls_executed,
                events=deque(self.events, maxlen=12),
            )
