"""GPU device buffer management for batch Smith-Waterman alignment."""

from __future__ import annotations

from typing import Any

from genomic_aligner.cuda.device import CUDANotAvailableError, require_cuda


class CUDABufferPool:
    """Reusable GPU device buffers for batch Smith-Waterman execution.

    Buffers grow on demand and are reused across batches of equal or smaller
    size to avoid repeated cudaMalloc/cudaFree overhead.
    """

    def __init__(self, stream: Any | None = None) -> None:
        self._buffers: dict[str, Any] = {}
        self._capacities: dict[str, int] = {}
        self._stream = stream

    def ensure_array(self, key: str, shape: tuple[int, ...], dtype: Any) -> Any:
        """Return a device array of at least the requested capacity."""
        require_cuda()
        from numba import cuda
        import numpy as np

        needed = 1
        for dim in shape:
            needed *= dim

        existing = self._buffers.get(key)
        cap = self._capacities.get(key, 0)
        if existing is not None and cap >= needed and existing.dtype == np.dtype(dtype):
            return existing

        try:
            arr = cuda.device_array(
                shape,
                dtype=dtype,
                stream=self._stream if self._stream is not None else 0,
            )
        except Exception as exc:
            raise MemoryError(
                f"Failed to allocate CUDA device buffer '{key}' with shape {shape} and dtype {dtype}: {exc}"
            ) from exc

        self._buffers[key] = arr
        self._capacities[key] = needed
        return arr

    def release(self) -> None:
        """Release all held device buffer references."""
        self._buffers.clear()
        self._capacities.clear()

    def __enter__(self) -> CUDABufferPool:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()
