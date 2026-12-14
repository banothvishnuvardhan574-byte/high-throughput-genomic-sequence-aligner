# Alignment Performance Baseline

## Running the benchmark

Run the timing and memory benchmark from the repository root:

```powershell
python -m src.benchmark.benchmark
```

The command tests identical sequences made by repeating `ACGT` at 100, 500,
1,000, and 2,000 bp. It makes three timed alignment calls per size and one
separate `tracemalloc` measurement. `benchmark_alignment` can also be used
directly with any two-sequence alignment function; its default is five timing
iterations. `measure_memory` reports Python-tracked current and peak
allocations in MiB. It does not include allocations made by native libraries
that are not tracked by Python's allocator.

## Measurements

The following comparison ran both implementations sequentially in the same
Python 3.11.9 process on this Windows machine. Each timing is the average of
five calls on the identical sequences. Peak memory is from one separate
traced call per implementation. The baseline uses the pre-optimization code
from `main`; timings are sensitive to system load and should be treated as a
local reference, not a performance guarantee.

| Sequence length | Baseline avg (s) | Baseline min-max (s) | Baseline peak (MiB) | Optimized avg (s) | Optimized min-max (s) | Optimized peak (MiB) |
|---:|---:|---:|---:|---:|---:|---:|
| 100 bp | 0.002635 | 0.002102-0.003138 | 0.164 | 0.004146 | 0.002773-0.004987 | 0.086 |
| 500 bp | 0.104371 | 0.085968-0.120672 | 8.077 | 0.089566 | 0.080974-0.094953 | 6.147 |
| 1,000 bp | 0.561376 | 0.539735-0.582114 | 38.534 | 0.284457 | 0.256676-0.330677 | 30.858 |
| 2,000 bp | 1.364845 | 1.300304-1.431795 | 168.113 | 1.064125 | 0.988920-1.254902 | 137.496 |

At 100 bp, run-to-run noise dominates the small absolute runtime; the optimized
sample was slower in this comparison. For 500 bp and larger, the optimized
sample had a lower average runtime. At 2,000 bp, peak Python-tracked memory was
about 18% lower (168.113 MiB to 137.496 MiB). These measurements do not change
the algorithm's O(m x n) time and space complexity.

## Bottlenecks and changes

The full Smith-Waterman score matrix is the dominant memory cost. The previous
builder first retained every row as a list and then copied all rows into
tuples, temporarily holding both full representations. The updated builder
computes one row at a time and stores each completed row as a tuple, avoiding
that second full matrix during conversion. The full matrix remains necessary
for traceback, so peak memory still grows quadratically with sequence length.

Record batching was also microbenchmarked with 200,000 synthetic items and a
batch size of 1,000 over seven runs. The previous append loop had a median of
0.014399 s; the `islice`-based generator had a median of 0.004156 s (about 71%
lower in this microbenchmark). This measures Python batching overhead, not
alignment throughput. Batches remain bounded and preserve input order; records
are not split across batches.

## Next steps: CUDA

This pure-Python implementation remains the correctness reference. Future CUDA
work needs a compatible NVIDIA GPU and CUDA environment, an appropriate Numba
CUDA or PyCUDA implementation, and explicit handling of host/device transfers.
Benchmark kernel execution separately from transfer costs and compare GPU
results against this CPU implementation for correctness as well as runtime and
memory.
