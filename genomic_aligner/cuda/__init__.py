"""CUDA acceleration package for genomic_aligner."""

from genomic_aligner.cuda.device import (
    CUDADeviceInfo,
    CUDANotAvailableError,
    cuda_unavailable_reason,
    get_cuda_device_info,
    is_cuda_available,
    require_cuda,
)
from genomic_aligner.cuda.memory import CUDABufferPool
from genomic_aligner.cuda.smith_waterman_cuda import (
    BackendType,
    align_batch_with_backend,
    align_with_backend,
    smith_waterman_batch_cuda,
    smith_waterman_cuda,
)

__all__ = [
    "BackendType",
    "CUDABufferPool",
    "CUDADeviceInfo",
    "CUDANotAvailableError",
    "align_batch_with_backend",
    "align_with_backend",
    "cuda_unavailable_reason",
    "get_cuda_device_info",
    "is_cuda_available",
    "require_cuda",
    "smith_waterman_batch_cuda",
    "smith_waterman_cuda",
]
