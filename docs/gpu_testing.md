# GPU alignment testing

## CPU reference

`src.alignment.smith_waterman.smith_waterman` is the correctness reference.
The GPU API `smith_waterman_gpu_score` returns the maximum local-alignment
score and is compared directly with the CPU result.

The default scoring values are match `+2`, mismatch `-1`, and gap `-2`.
Expected scores for the requested examples are:

| Reference | Query | Expected score | Case |
|---|---|---:|---|
| `ACGT` | `ACGT` | 8 | Exact match |
| `ACGT` | `AGGT` | 5 | Mismatch |
| `AAAA` | `TTTT` | 0 | No positive local alignment |
| `GATTACA` | `GATACA` | 10 | Deletion |

The test module also checks custom scoring, empty inputs, and invalid DNA
characters.

## Results on the development machine

The four examples and additional edge cases passed with Numba CUDA simulation:

```text
$env:NUMBA_ENABLE_CUDASIM = "1"
python -m pytest -q tests\test_gpu_smith_waterman.py
Remove-Item Env:NUMBA_ENABLE_CUDASIM
```

Result:

```text
8 passed
```

With the normal runtime, the same test file reports `3 passed, 5 skipped`.
The skipped tests require a usable CUDA runtime. The development machine has
an RTX 3050 visible to `nvidia-smi`, but an actual kernel launch fails because
`nvvm.dll` is unavailable. Thus, simulated score agreement is verified;
hardware compilation and execution are not verified on this machine.

Run the complete project suite with:

```powershell
python -m pytest -q
```

The normal-runtime full-suite result on this machine was `89 passed, 5
skipped`; the skipped cases are the CUDA-dependent comparisons described above.

For simulator tests, set `NUMBA_ENABLE_CUDASIM=1` in the environment before
starting pytest. See [CUDA setup](cuda_setup.md) for environment details and
the simulator's limitations.
