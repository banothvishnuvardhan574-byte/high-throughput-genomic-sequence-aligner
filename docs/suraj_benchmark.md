# Accelerated Smith-Waterman Benchmark Report

**Author:** Suraj Narayan Kotrange (\suraj-internship-development\)  
**Date:** 18 December 2026  
**Environment:** Windows, Python 3.15.0, \
umba==0.68.1\, \
umpy==2.5.4\  
**Command:** \python -m src.benchmark.compare_alignment\  
**Active Backend:** \
umba\ (\@njit(cache=True)\ with contiguous \
p.int32\ DP matrix)

## Methodology

- Deterministic synthetic identical DNA sequences (\ACGT\ motif) at 100, 300, 500, and 1,000 bp.
- One warm-up call executed before timing so Numba JIT compilation overhead is excluded from steady-state measurements.
- Median wall-clock time across 3 iterations per length (\	ime.perf_counter\).
- Peak Python-traced memory measured separately via \	racemalloc\.
- Equivalence verified directly via \AlignmentResult\ equality (\score\, aligned strings, and \identity_percentage\).

## Measured Results

| Length (bp) | Reference (ms) | Numba Fast (ms) | Speedup | Reference Peak (MiB) | Fast Peak (MiB) | Exact Match |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 100 | 1.63 | 0.13 | **12.16x** | 0.087 | 0.043 | True |
| 300 | 23.35 | 0.48 | **48.76x** | 0.716 | 0.355 | True |
| 500 | 41.21 | 0.96 | **43.02x** | 1.956 | 0.973 | True |
| 1000 | 237.02 | 6.07 | **39.06x** | 14.954 | 3.853 | True |

## Key Takeaways

- Replacing the pure-Python tuple-of-tuples DP loop with a Numba-compiled \
p.int32\ kernel delivers **39x–49x speedup** for 300–1,000 bp alignments.
- Peak Python-traced memory drops by **~50% at 100–500 bp** and **~74% (3.88x lower) at 1,000 bp**.
- Exact alignment equivalence holds across every tested sequence length.
- Graceful NumPy fallback ensures environments where Numba DLL loading is blocked still run without crashing.

## Test Verification

- \python -m pytest -v\ -> **80 passed in 1.90s**.
