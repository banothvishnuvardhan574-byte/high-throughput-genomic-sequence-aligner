# Concurrent pipeline throughput benchmark

Run the end-to-end comparison on a host with a functioning Numba CUDA device:

```powershell
python -m genomic_aligner.benchmarks.concurrent_pipeline_benchmark data\sample.fastq ACGTACGT --batch-size 128
```

The command runs the same query file and reference through the sequential CPU
service and the concurrent CUDA service. It compares all structured alignment
results before returning measurements; a parity mismatch raises an error.
The reference may be a raw DNA sequence or a path to a single-record FASTA or
FASTQ file.

## Reported fields

| Field | Meaning |
| --- | --- |
| `sequential_total_seconds` | Wall time for CPU ingestion and alignment |
| `concurrent_total_seconds` | Wall time for concurrent ingestion, CUDA, and traceback |
| `sequential_sequences_per_second` | Sequence count divided by sequential wall time |
| `concurrent_sequences_per_second` | Sequence count divided by concurrent wall time |
| `cpu_preparation_seconds` | Sum of parsing/validation time spent preparing batches |
| `gpu_transfer_seconds` | CUDA-event time for host-to-device and device-to-host copies |
| `gpu_execution_seconds` | CUDA-event time for the Smith-Waterman kernel |

CPU preparation overlaps with GPU execution, so phase times are diagnostic
components and should not be added together to estimate wall time. The
concurrent total includes CPU traceback reconstruction. Compare throughput on
the same machine, input, reference, scoring configuration, and batch size;
small inputs may be slower on the GPU because launch and transfer overhead
dominate.

## Measurement status

This development environment reports that Numba cannot access a CUDA device.
GPU throughput numbers were therefore not fabricated or inferred from the
CUDA simulator. The benchmark command fails explicitly when CUDA is
unavailable. Run it on a CUDA-enabled host to capture an actual sequential vs.
concurrent comparison.

A separate CPU-only streaming baseline on this host processed 250 synthetic
60-base queries against a 60-base reference in 5.217 seconds (47.92
sequences/second; 71.14 KiB Python-tracked peak memory). This is a single
sequential measurement from `genomic_aligner.benchmarks.pipeline_benchmark`;
it is not a GPU comparison and does not establish a concurrency speedup.
