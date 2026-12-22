# CUDA Smith-Waterman score calculation

## Current implementation

`src/alignment/gpu_smith_waterman.py` provides
`smith_waterman_gpu_score(sequence_1, sequence_2, scoring=None)`. The
pure-Python `src.alignment.smith_waterman.smith_waterman` remains the reference.
Both use local alignment with default match, mismatch, and gap scores of +2,
-1, and -2. The GPU function returns the maximum score only; it does not
perform traceback or construct aligned sequences.

The CUDA kernel processes one anti-diagonal per launch. Cells on a diagonal
depend only on earlier diagonals, so their updates can run in parallel. Each
cell uses the Smith-Waterman recurrence:

```text
H[i, j] = max(0, H[i-1, j-1] + substitution,
                 H[i-1, j] + gap,
                 H[i, j-1] + gap)
```

Sequences are validated and encoded as contiguous `uint8` ASCII arrays. Scores
and the dynamic-programming matrix use `int32`. The host launches a boundary
initialization kernel followed by one kernel launch per anti-diagonal, then
reads the maximum score back.

## Memory and transfer investigation

Each call currently allocates two device input arrays, one full
`int32` score matrix, and one `int32` maximum-score value. The matrix has
`(len(sequence_1) + 1) * (len(sequence_2) + 1)` entries. Its boundary cells
are initialized on the device, avoiding a host-created zero matrix transfer.
The score matrix remains on the device; an atomic maximum is reduced there and
only that scalar is copied back.

The two encoded input sequences are copied from host memory to device memory.
This is not zero-copy. Device arrays are newly allocated for each call; there
is no reusable allocation or memory pool. The matrix still consumes quadratic
device memory, and launching a kernel for every anti-diagonal adds launch
overhead, especially for short inputs.

Potential follow-up work includes reusing device allocations across calls and
evaluating a rolling-diagonal score-only representation to reduce matrix
storage. These optimizations are not implemented or benchmarked here. GPU
traceback would also require retaining or reconstructing additional state.

## Verification status

The four requested examples produce Python reference scores 8, 5, 0, and 10
for exact match, mismatch, no positive local match, and deletion, respectively.
They match the CUDA-kernel implementation under Numba's CUDA simulator. On the
current Windows machine, `nvidia-smi` detects an RTX 3050, but Numba CUDA kernel
compilation fails because `nvvm.dll` is unavailable. Therefore hardware
execution and GPU performance have not been verified on this machine.
