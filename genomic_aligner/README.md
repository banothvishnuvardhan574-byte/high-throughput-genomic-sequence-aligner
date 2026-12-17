# High-Throughput Genomic Sequence Aligner (`genomic_aligner/`)

**Organization:** Zaalima Development Pvt. Ltd.  
**Developer:** Tirth (`Tirth1907`)  
**Branch:** `tirth-internship-development`

## Project Overview & Objectives
This isolated workspace (`genomic_aligner/`) contains the four-week internship implementation of a high-throughput genomic sequence aligner capable of terabyte-scale FASTA/FASTQ ingestion, GPU-accelerated Smith-Waterman alignment, Cython-based indexing, concurrent CPU/GPU execution, and VCF variant calling.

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

---

## Smith-Waterman Baseline (`alignment/smith_waterman.py`)

### Algorithm & Scoring System
Smith-Waterman performs **local sequence alignment**, finding the highest-scoring pair of substrings between two sequences.
- **Match (`match > 0`, default `2`):** Added when aligned bases are identical.
- **Mismatch (`mismatch <= 0`, default `-1`):** Added when aligned bases differ.
- **Gap (`gap < 0`, default `-2`):** Added for an insertion or deletion (`-`).

### Dynamic Programming Approach
A `(len(seq1) + 1) x (len(seq2) + 1)` matrix `H` is initialized with `0` in row 0 and column 0. Each cell `H[i][j]` is computed as:
`H[i][j] = max(0, H[i-1][j-1] + sub, H[i-1][j] + gap, H[i][j-1] + gap)`
Clamping at `0` allows local alignments to start at any position without penalty from preceding mismatches.

### Traceback
Starting from the cell `(best_i, best_j)` with the maximum score in `H`, traceback steps backward through diagonal (match/mismatch), up (deletion in `seq2`), or left (insertion in `seq2`) transitions until reaching a cell with score `0`. It returns the aligned substrings, maximum score, and 0-based `[start, end)` coordinates for both sequences.

### Usage Example
```python
from genomic_aligner.alignment.smith_waterman import smith_waterman

result = smith_waterman("TTTTACGTGGGG", "AAAACGTCCC", match=2, mismatch=-1, gap=-2)
print(result.score, result.aligned_seq1, result.aligned_seq2)
print(f"seq1[{result.start1}:{result.end1}], seq2[{result.start2}:{result.end2}]")
```

### Testing Instructions
```bash
pytest genomic_aligner/tests/test_smith_waterman.py -v
```

---

## Four-Week Roadmap
- **Week 1:** FASTA/FASTQ ingestion, chunked & `mmap` reading, pure-Python Smith-Waterman baseline.
- **Week 2:** CUDA kernel implementation, GPU memory pooling, zero/minimized-copy transfers, parity tests.
- **Week 3:** `concurrent.futures` CPU I/O, CPU/GPU overlap, Cython BWT/FM-Index, Rich/Textual dashboard.
- **Week 4:** Benchmarking vs. Bowtie2/BWA, reads/sec metrics, VCF generation, final integration & docs.

## Daily Git Commit Conventions
- Work exclusively on `tirth-internship-development`.
- Use conventional prefixes: `feat:`, `perf:`, `test:`, `docs:`, `chore:`.
- Keep Python orchestration and CUDA kernel commits separate where practical.
