# High-Throughput Genomic Sequence Aligner — Internship Development Workspace

**Organization:** Zaalima Development Pvt. Ltd.  
**Developer:** Tirth (`Tirth1907`)  
**Branch:** `tirth-internship-development`

## Project Overview & Objectives
This isolated workspace contains the four-week internship implementation of a high-throughput genomic sequence aligner capable of terabyte-scale FASTA/FASTQ ingestion, GPU-accelerated Smith-Waterman alignment, Cython-based indexing, concurrent CPU/GPU execution, and VCF variant calling.

## Architecture (Python + CUDA)
- **Python Orchestration:** Handles chunked/memory-mapped I/O, `concurrent.futures` prefetching, CUDA stream scheduling, and Rich/Textual terminal telemetry.
- **CUDA Kernels:** Executes parallel Smith-Waterman alignment on GPU with reusable device memory pools and minimized host-device transfers.
- **Cython Indexing:** Provides fast BWT/FM-Index seed lookup.

## Directory Responsibilities
- `ingestion/` — Chunked & memory-mapped (`mmap`) FASTA/FASTQ readers.
- `alignment/` — Pure-Python Smith-Waterman baseline (scoring + traceback).
- `cuda/` — Numba CUDA / PyCUDA kernels, memory pooling, and async transfers.
- `indexing/` — Cython-based BWT / FM-Index extensions.
- `orchestration/` — `concurrent.futures` pipeline and CPU/GPU execution overlap.
- `dashboard/` — Rich/Textual terminal progress and throughput dashboard.
- `variant_calling/` — VCF report generation from alignment outputs.
- `benchmarks/` — Reads/sec telemetry and Bowtie2/BWA comparison scripts.
- `tests/` — Unit, GPU-vs-CPU parity, and memory-bound stress tests.
- `docs/` — Architecture, memory optimization, and scalability documentation.
- `config/` — Runtime and benchmark configuration files.

## Four-Week Roadmap
- **Week 1:** FASTA/FASTQ ingestion, chunked & `mmap` reading, pure-Python Smith-Waterman baseline.
- **Week 2:** CUDA kernel implementation, GPU memory pooling, zero/minimized-copy transfers, parity tests.
- **Week 3:** `concurrent.futures` CPU I/O, CPU/GPU overlap, Cython BWT/FM-Index, Rich/Textual dashboard.
- **Week 4:** Benchmarking vs. Bowtie2/BWA, reads/sec metrics, VCF generation, final integration & docs.

## Testing & Benchmarking Strategy
- Validate all GPU alignment scores and tracebacks against the pure-Python Smith-Waterman baseline (`pytest`).
- Verify bounded RAM usage on large/terabyte-scale FASTA/FASTQ inputs.
- Measure reads-per-second throughput and compare accuracy/speed against Bowtie2 and BWA.

## Daily Git Commit Conventions
- Work exclusively on `tirth-internship-development`.
- Use conventional prefixes: `feat:`, `perf:`, `test:`, `docs:`, `chore:`.
- Keep Python orchestration and CUDA kernel commits separate where practical.
