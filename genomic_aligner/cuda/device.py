"""CUDA device detection and availability checking for genomic_aligner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class CUDANotAvailableError(RuntimeError):
    """Raised when CUDA execution is requested but hardware or runtime is unavailable."""


@dataclass(frozen=True)
class CUDADeviceInfo:
    """Metadata describing an available CUDA GPU device."""

    device_id: int
    name: str
    compute_capability: tuple[int, int]
    total_memory_bytes: int | None = None


def _import_numba_cuda() -> tuple[Any, Any] | tuple[None, str]:
    try:
        import numpy as np  # noqa: F401
    except ImportError as exc:
        return None, f"NumPy is not installed: {exc}"

    try:
        from numba import cuda
    except ImportError as exc:
        return None, f"Numba is not installed: {exc}"

    return cuda, ""


def cuda_unavailable_reason() -> str | None:
    """Return a human-readable reason if CUDA is unavailable, or None if available."""
    cuda_mod, err = _import_numba_cuda()
    if cuda_mod is None:
        return err

    try:
        if not cuda_mod.is_available():
            return "Numba CUDA reports no available CUDA device or driver."
    except Exception as exc:  # pragma: no cover - defensive against driver errors
        return f"CUDA availability check failed: {exc}"

    return None


def is_cuda_available() -> bool:
    """Return True if Numba CUDA and at least one CUDA device are available."""
    return cuda_unavailable_reason() is None


def get_cuda_device_info(device_id: int = 0) -> CUDADeviceInfo | None:
    """Return CUDADeviceInfo for the given device_id, or None if CUDA is unavailable."""
    cuda_mod, _ = _import_numba_cuda()
    if cuda_mod is None:
        return None

    try:
        if not cuda_mod.is_available():
            return None
        cuda_mod.select_device(device_id)
        dev = cuda_mod.get_current_device()
        raw_name = getattr(dev, "name", b"Unknown CUDA Device")
        name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
        cc = tuple(getattr(dev, "compute_capability", (0, 0)))
        total_mem: int | None = None
        try:
            with cuda_mod.defer_cleanup():
                mem_info = cuda_mod.current_context().get_memory_info()
                total_mem = int(mem_info[1])
        except Exception:
            total_mem = None
        return CUDADeviceInfo(
            device_id=device_id,
            name=name,
            compute_capability=(int(cc[0]), int(cc[1])),
            total_memory_bytes=total_mem,
        )
    except Exception:
        return None


def require_cuda() -> None:
    """Raise CUDANotAvailableError if CUDA is not available."""
    reason = cuda_unavailable_reason()
    if reason is not None:
        raise CUDANotAvailableError(reason)
