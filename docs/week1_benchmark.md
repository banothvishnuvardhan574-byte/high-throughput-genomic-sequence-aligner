# Week 1 Alignment Benchmark

## Measurement method

Measurements were collected on 15 December 2026 using the pure-Python
Smith-Waterman implementation and the existing benchmark runner:

```powershell
.\venv\Scripts\python.exe -m src.benchmark.benchmark
```

The machine ran Windows 11 Home Single Language and Python 3.11.9 on an AMD
Ryzen 7 7445HS with Radeon 740M Graphics. For each size, both inputs were the
same deterministic sequence (`ACGT` repeated and truncated to the requested
length). The timing is the mean of three calls, with the observed minimum and
maximum shown. Peak memory is measured separately using Python's `tracemalloc`;
native allocations are not included. The benchmark reports CPU execution; no
CUDA kernel or GPU speedup was measured.

## Results

The default match score is +2, so the exact-match score is twice the sequence
length.

| Dataset | Sequence length | Alignment score | Average time (s) | Min-max time (s) | Peak Python memory (MiB) |
|---|---:|---:|---:|---:|---:|
| Small | 100 bp | 200 | 0.003876 | 0.003330-0.004638 | 0.086 |
| Medium | 500 bp | 1,000 | 0.092326 | 0.081699-0.108905 | 6.147 |
| Large | 1,000 bp | 2,000 | 0.247745 | 0.232858-0.274645 | 30.858 |
| Extra large | 2,000 bp | 4,000 | 1.204903 | 1.188878-1.214354 | 137.496 |

These are local measurements, not performance guarantees. Runtime and memory
can vary with machine load, Python version, and input composition.

## Bottlenecks and limitations

- Smith-Waterman runs in O(m x n) time and retains a full scoring matrix for
  traceback. Memory therefore increases rapidly with sequence length; the
  2,000 bp identical-input case used 137.496 MiB of Python-tracked peak memory.
- The ingestion pipeline streams records, but each pairwise alignment still
  builds its complete dynamic-programming matrix. Batching or streaming input
  does not remove that per-alignment cost.
- FASTQ quality strings are validated but are not incorporated into alignment
  scores.
- IUPAC ambiguity symbols are accepted, but scoring currently treats symbols
  as matching only when their characters are identical.
- No CUDA implementation or GPU comparison is included in this Week 1 report.

Future performance work should preserve this CPU implementation as a
correctness reference, measure device-transfer overhead separately, and test
GPU results against the same sequences and scoring configuration.
