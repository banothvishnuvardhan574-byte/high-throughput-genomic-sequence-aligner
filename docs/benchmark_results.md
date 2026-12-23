# GPU benchmark results

## What the benchmark measures

Run `src.benchmark.gpu_benchmark.benchmark_gpu_alignment` on a machine with a
working Numba CUDA runtime:

```python
from src.benchmark.gpu_benchmark import benchmark_gpu_alignment

results = benchmark_gpu_alignment(
    "ACGT" * 25,
    "ACGT" * 25,
    iterations=5,
    batch_pairs=[
        ("ACGT" * 25, "ACGT" * 25),
        ("GATTACA", "GATACA"),
    ],
)
print(results)
```

The returned seconds are:

| Key | Measurement |
|---|---|
| `cpu_seconds` | Average score-only Python Smith-Waterman matrix computation |
| `gpu_transfer_seconds` | One forced host-to-device input copy with CUDA synchronization; excludes encoding and allocation |
| `gpu_kernel_seconds` | Average CUDA kernel-launch sequence with synchronization; excludes transfers |
| `gpu_individual_seconds` | Average warmed single-pair GPU call, including validation, synchronization, and scalar result copy |
| `gpu_batch_seconds` | Average warmed sequential batch call over `batch_pairs` |

Kernel timings exclude initial compilation/allocation by warming up before
measurement. The transfer timing starts after host encoding and workspace
allocation, and explicitly forces the two input copies. CPU and GPU scores are
compared before reporting timings. `NUMBA_ENABLE_CUDASIM=1` is useful for
correctness tests only; its timing is not representative of a GPU.

## Results on this development environment

The benchmark was not run on CUDA hardware. Using Numba `0.68.1` from the
project's `venv`, `cuda.is_available()` returned `False`. Consequently, no GPU
transfer or kernel timing is available and this run cannot establish whether
the GPU is faster than the CPU.

The score-only CPU baseline was measured with `time.perf_counter()` over three
runs per case on this Windows development machine:

| Reference/query length | Average CPU score time (seconds) |
|---:|---:|
| 100 / 100 | 0.005923 |
| 500 / 500 | 0.170887 |
| 1000 / 1000 | 0.685077 |

These are local observations, not portable performance guarantees. The CUDA
simulator run passed all 19 GPU memory, batch, performance-interface, and
accuracy tests. With the normal runtime, the same targeted test files reported
8 passed and 11 skipped because CUDA is unavailable. Actual GPU-vs-CPU
throughput comparison remains to be measured on a CUDA-enabled host.

The full project suite also passed: 127 passed and 11 CUDA-dependent tests
skipped with the normal runtime; 138 passed with CUDA simulation enabled.
