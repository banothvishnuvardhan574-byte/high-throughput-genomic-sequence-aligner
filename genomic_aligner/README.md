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

## Chunked FASTA/FASTQ Ingestion (`ingestion/`)

### Streaming & Memory Efficiency
The `genomic_aligner/ingestion/` package reads FASTA (`.fasta`, `.fa`) and FASTQ (`.fastq`, `.fq`) files in fixed-size text chunks (`chunk_size`, default `65536` characters) using generators (`iter_text_chunks`, `iter_lines_chunked`). Partial lines split across chunk boundaries are buffered until complete, so only one chunk and the active record are held in memory at a time.

### Usage Examples
```python
from genomic_aligner.ingestion import (
    align_records_to_reference,
    chunk_records,
    ingest_sequences,
)

# Stream FASTA or FASTQ records with a custom chunk size
for record in ingest_sequences("data/sample.fastq", chunk_size=4096):
    print(record.id, len(record.sequence), record.quality)

# Batch records and align against a reference sequence
records = ingest_sequences("data/sample.fasta", chunk_size=8192)
for record, result in align_records_to_reference(records, "ATGCGTACGTAGCTAGCTAG"):
    print(record.id, result.score, result.aligned_seq1)

# Group streamed records into bounded batches
for batch in chunk_records(ingest_sequences("data/sample.fasta"), batch_size=100):
    print(f"Batch size: {len(batch)}")
```

### Known Limitations
- Multi-line FASTQ sequences or quality strings are not supported; FASTQ records must follow the standard 4-line format.
- Input files are assumed to be UTF-8 encoded plain text (gzipped `.gz` files are not yet decompressed automatically).

### Memory-Mapped (`mmap`) Ingestion
Memory mapping (`mmap`) maps a file directly into the process's virtual address space so the OS kernel pages in only the regions accessed, without reading the entire file into Python heap memory.

Select the ingestion method via `method="streaming" | "chunked" | "mmap"`:
```python
from genomic_aligner.ingestion import ingest_sequences

# Memory-mapped ingestion with a 64 KiB slice size
for record in ingest_sequences("data/sample.fastq", method="mmap", chunk_size=65536):
    print(record.id, len(record.sequence))
```

**Choosing a method:**
- `streaming`: Lowest Python heap overhead for standard line-by-line sequential reads.
- `chunked`: Explicit fixed-size text chunking with predictable read buffer sizes.
- `mmap`: Useful for very large files when leveraging OS page-cache mapping; supports configurable `chunk_size` slices.

**Platform & Memory Considerations:**
- On 64-bit OSes, large files can be mapped without loading them into RAM, though virtual address space limits still apply.
- On Windows, an open `mmap` locks the underlying file until closed; `iter_mmap_chunks` uses context managers to release both the map and file handle on completion, early exit, or error.
- Empty (0-byte) files cannot be memory-mapped by the OS; `iter_mmap_chunks` handles them safely by returning immediately.

### Ingestion Benchmark
```powershell
python -m genomic_aligner.benchmarks.ingestion_benchmark
```

### Testing Instructions
```bash
python -m pytest genomic_aligner/tests/test_ingestion.py genomic_aligner/tests/test_mmap_ingestion.py -v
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
