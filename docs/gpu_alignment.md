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

`GPUWorkspace` lazily allocates two device input arrays, one full `int32` score
matrix, and one `int32` maximum-score value. It reuses these buffers for
sequential calls and grows them only when an input exceeds the current
capacity. This is explicit device-array reuse, not a CUDA memory pool. The
matrix has `(len(sequence_1) + 1) * (len(sequence_2) + 1)` entries, so memory
use remains quadratic.

Sequences are encoded as `uint8` ASCII arrays. An unchanged normalized
sequence in the same input slot is not uploaded again; changed inputs still
require host-to-device copies, so this is not zero-copy. The kernel initializes
matrix boundaries on device, reduces the maximum score there, and copies back
only that scalar. `smith_waterman_gpu_batch` processes variable-length pairs
sequentially with a shared workspace; it is not a single batched kernel.
Launching one kernel per anti-diagonal still adds overhead, especially for
short inputs.

See [GPU memory optimization](gpu_memory_optimization.md) for workspace and
batch usage, and [GPU benchmark results](benchmark_results.md) for measurement
definitions and the current hardware verification status. GPU traceback would
require retaining or reconstructing additional state.

## Verification status

The four requested examples produce Python reference scores 8, 5, 0, and 10
for exact match, mismatch, no positive local match, and deletion, respectively.
They match the CUDA-kernel implementation under Numba's CUDA simulator. The
current Windows environment reports `cuda.is_available() == False` with Numba
0.68.1. A previous device check detected an RTX 3050, but the CUDA runtime was
unavailable because `nvvm.dll` was missing. Hardware execution and GPU
performance have therefore not been verified on this machine.
