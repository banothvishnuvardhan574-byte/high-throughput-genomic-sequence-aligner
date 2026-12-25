# Concurrent CPU-GPU execution

The integrated `genomic_aligner` package provides an opt-in streaming CUDA
pipeline. The existing sequential `AlignmentService.iter_align` and
`align_file` APIs are unchanged.

```python
from genomic_aligner.alignment.service import AlignmentService

service = AlignmentService(backend="gpu", batch_size=128)
for result in service.iter_align_concurrent(
    "data/sample.fastq",
    "ACGTACGT",
):
    print(result.record_id, result.score, result.identity)
```

`align_file_concurrent` collects the same output in a list. The concurrent
methods require a working CUDA device; unlike `backend="auto"` in the
sequential API, they do not silently fall back to CPU alignment.

## Scheduling and synchronization

1. A single reader thread parses and validates at most one upcoming batch.
2. The caller submits the current batch's pinned host-to-device copies and
   Smith-Waterman kernel to a dedicated Numba CUDA stream.
3. While that stream works, the reader thread prepares the next batch.
4. The stream copies score/end-coordinate outputs to pinned host arrays and is
   synchronized before the caller reads them.
5. Traceback reconstruction and result callbacks run on the caller thread;
   results remain in input order.

Device buffers are retained for the duration of the operation and reused
across batches. This overlaps file preparation with GPU work, but does not
overlap multiple GPU batches or run CPU traceback concurrently. The GPU kernel
computes scores and end coordinates; traceback reconstructs the complete
alignment from those coordinates on the CPU.

CUDA errors, file errors, and validation errors propagate to the caller. A
failed batch yields no partial results for that batch. Results from earlier
batches may already have been yielded by the iterator.

## Tests

```powershell
python -m pytest genomic_aligner\tests\test_cuda_streams.py genomic_aligner\tests\test_concurrent_batches.py -v
```

CUDA hardware tests are skipped when Numba cannot access a compatible device.
The concurrent service tests mock the GPU call to verify ordering,
prefetching, CPU-result parity, and error propagation without requiring a GPU.
