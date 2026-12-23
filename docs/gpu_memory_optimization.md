# GPU memory and batch alignment

`src.alignment.gpu_smith_waterman.GPUWorkspace` owns reusable CUDA buffers for
the two encoded sequences, the Smith-Waterman matrix, and the maximum score.
Buffers are allocated on the first non-empty alignment and grow only when a
later input exceeds their capacity. They are reused for subsequent sequential
alignments; this is explicit buffer reuse, not a CUDA memory pool.

The convenience function reuses a module-level workspace:

```python
from src.alignment.gpu_smith_waterman import smith_waterman_gpu_score

score = smith_waterman_gpu_score("ACGT", "AGGT")
```

Create a separate workspace to control its lifetime:

```python
from src.alignment.gpu_smith_waterman import GPUWorkspace

workspace = GPUWorkspace()
first_score = workspace.score("ACGT", "ACGT")
second_score = workspace.score("ACGT", "AGGT")
```

Each validated sequence is converted to a contiguous `uint8` ASCII array.
Uploads are skipped when the same normalized sequence is already in the
corresponding device buffer. The CUDA kernel initializes the score matrix
boundaries and maximum-score value on device; only the final scalar score is
copied back. This is not zero-copy: new sequence contents still require
host-to-device transfers.

`smith_waterman_gpu_batch(pairs)` accepts an iterable of `(sequence_1,
sequence_2)` pairs and returns scores in input order. It processes pairs
sequentially with one workspace, safely growing buffers when a later pair has
longer sequences. It is not a single batched CUDA kernel or concurrent batch
execution. Calls using the module-level workspace are serialized; a
user-supplied `GPUWorkspace` is mutable and should not be shared by concurrent
calls.

The score matrix remains quadratic in sequence lengths. Buffer reuse can
reduce repeated allocation overhead, but does not reduce the matrix's peak
size or anti-diagonal kernel launch count.

## Correctness checks

The CPU Smith-Waterman implementation remains the reference. Run the GPU
correctness, workspace reuse, and variable-length batch tests with CUDA
simulation:

```powershell
$env:NUMBA_ENABLE_CUDASIM = "1"
python -m pytest -q tests\test_gpu_memory.py tests\test_batch_alignment.py tests\test_gpu_smith_waterman.py
Remove-Item Env:\NUMBA_ENABLE_CUDASIM
```

CUDA simulation verifies algorithmic behavior and buffer reuse, but does not
measure hardware performance or establish actual device-memory transfer
behavior.
