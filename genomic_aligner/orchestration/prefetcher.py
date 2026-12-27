"""Asynchronous bounded-queue batch prefetcher for streaming sequence ingestion."""

from __future__ import annotations

import queue
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from genomic_aligner.ingestion.chunk_reader import DEFAULT_CHUNK_SIZE
from genomic_aligner.ingestion.fasta_parser import IngestionMethod
from genomic_aligner.ingestion.pipeline import ingest_sequences
from genomic_aligner.ingestion.record import SequenceRecord

_SENTINEL = object()


class _ProducerError:
    def __init__(self, exc: BaseException) -> None:
        self.exc = exc


class AsyncBatchPrefetcher:
    """Prefetch sequence batches in a background thread with bounded backpressure."""

    def __init__(
        self,
        input_path: str | Path,
        *,
        batch_size: int = 128,
        prefetch_batches: int = 2,
        method: IngestionMethod = "chunked",
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        allow_empty_sequence: bool = False,
        file_format: str | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if prefetch_batches <= 0:
            raise ValueError("prefetch_batches must be positive")

        self.input_path = input_path
        self.batch_size = batch_size
        self.prefetch_batches = prefetch_batches
        self.method = method
        self.chunk_size = chunk_size
        self.allow_empty_sequence = allow_empty_sequence
        self.file_format = file_format

        self._queue: queue.Queue[Any] = queue.Queue(maxsize=prefetch_batches)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._started = False

    def start(self) -> None:
        """Start the background prefetching thread."""
        if self._started:
            return
        self._started = True
        self._thread = threading.Thread(
            target=self._produce,
            name="genomic-aligner-prefetcher",
            daemon=True,
        )
        self._thread.start()

    def _put_with_stop(self, item: Any) -> bool:
        while not self._stop_event.is_set():
            try:
                self._queue.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _produce(self) -> None:
        try:
            records = ingest_sequences(
                self.input_path,
                method=self.method,
                chunk_size=self.chunk_size,
                allow_empty_sequence=self.allow_empty_sequence,
                file_format=self.file_format,
            )
            batch: list[SequenceRecord] = []
            for record in records:
                if self._stop_event.is_set():
                    return
                batch.append(record)
                if len(batch) >= self.batch_size:
                    if not self._put_with_stop(batch):
                        return
                    batch = []
            if batch and not self._stop_event.is_set():
                self._put_with_stop(batch)
        except BaseException as exc:
            self._put_with_stop(_ProducerError(exc))
        finally:
            self._put_with_stop(_SENTINEL)

    def __iter__(self) -> Iterator[list[SequenceRecord]]:
        self.start()
        try:
            while True:
                item = self._queue.get()
                if item is _SENTINEL:
                    break
                if isinstance(item, _ProducerError):
                    raise item.exc
                yield item
        finally:
            self.close()

    def close(self) -> None:
        """Signal the producer to stop and join the background thread."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def __enter__(self) -> AsyncBatchPrefetcher:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
