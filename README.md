# High-Throughput Genomic Sequence Aligner

[![Tests](https://github.com/banothvishnuvardhan574-byte/high-throughput-genomic-sequence-aligner/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/banothvishnuvardhan574-byte/high-throughput-genomic-sequence-aligner/actions/workflows/tests.yml)

A Python foundation for high-throughput genomic sequence ingestion and local
alignment. It parses FASTA and FASTQ records, validates DNA sequences, and
aligns query records to a reference with a pure-Python Smith-Waterman
implementation. The included sample data is synthetic and contains no patient
information.

## Architecture

```text
FASTA / FASTQ file
        |
        v
format detection -> streaming parser -> sequence validation
                                      |
                                      v
                              alignment service
                                      |
                                      v
                           Smith-Waterman result
```

The `src/parsers` modules provide format-specific record parsing.
`src/ingestion` validates records and includes independent chunked and
memory-mapped byte readers. `src/services/alignment_service.py` streams
validated records through the alignment engine while preserving record IDs.
The `src/benchmark` package measures execution time and Python-tracked memory.

## Requirements

- Python 3.11 or newer
- pip

## Setup on Windows (PowerShell)

From the project directory:

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, allow scripts for the current process with
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate
the environment again.

Numba is installed for future acceleration work. Its CUDA functionality
requires a compatible NVIDIA GPU and CUDA environment; today's reader runs on
the CPU.

The requirements file installs the project in editable mode, along with its
development test dependency. The repository's GitHub Actions workflow runs the
test suite on Windows with Python 3.11 for pushes to `main` and pull requests.

## Read sample sequences

```powershell
genomic-sequence-aligner
```

The default input is `data/sample.fasta`. Pass a FASTA or FASTQ file path to
read a different file:

```powershell
genomic-sequence-aligner data/sample.fastq
```

Supported extensions are `.fasta`, `.fa`, `.fastq`, and `.fq`. The reader
returns each record's identifier, sequence, and length. Application logs are
written to `logs/aligner.log`. You can also run the reader before installing
the console command with `python -m src.main [FILE]`.

To align every record in a query file to the single record in a reference
file (prepare a FASTA or FASTQ reference file containing exactly one record),
run:

```powershell
genomic-sequence-aligner data/sample.fastq --align-to path\to\reference.fasta
```

The CLI emits one JSON object per query with both identifiers, the local
alignment score, aligned sequences, and identity percentage. The reference
file must contain exactly one valid record.

## Streaming ingestion APIs

```python
from src.parsers.fasta import parse_fasta
from src.parsers.fastq import parse_fastq
from src.ingestion.chunk_reader import chunk_items

for fasta_record in parse_fasta("data/sample.fasta"):
    print(fasta_record["id"], fasta_record["sequence"])

for fastq_batch in chunk_items(parse_fastq("data/sample.fastq"), 100):
    print(len(fastq_batch))
```

Use `iter_binary_chunks` for fixed-size ordinary chunked reads and
`iter_mapped_chunks` for read-only memory-mapped chunks. The validator accepts
standard DNA bases and IUPAC DNA ambiguity codes. FASTQ quality strings must
match their sequence length and use printable ASCII characters.

The integrated APIs can also be called directly:

```python
from src.ingestion.pipeline import iter_sequence_records
from src.services.alignment_service import align_sequence_file

for record in iter_sequence_records("data/sample.fasta"):
    print(record["id"], record["sequence"])

reference = {
    "id": "reference",
    "description": "",
    "sequence": "ATGCGTACGTAGCTAGCTAG",
}
for result in align_sequence_file("data/sample.fastq", reference):
    print(result.to_dict())
```

## Local DNA sequence alignment

Use the pure-Python Smith-Waterman implementation to find the best local
alignment. Scores default to +2 for a match, -1 for a mismatch, and -2 for a
gap; pass a `ScoringConfig` to experiment with alternatives:

```python
from src.alignment import ScoringConfig, smith_waterman

result = smith_waterman(
    "ACGTACGT",
    "TTGTACGA",
    ScoringConfig(match=2, mismatch=-1, gap=-2),
)
print(result.to_dict())
```

The result includes the score, both aligned sequences, and identity percentage.
Empty inputs produce a zero-score empty alignment. Inputs are normalized to
uppercase and validated using the project's supported DNA/IUPAC alphabet.

## Run tests

```powershell
python -m pytest -v
```

Integration tests exercise both parsers through validation and Smith-Waterman,
including invalid FASTA, multiple records, empty-sequence alignment behavior,
and CLI output.

## Performance benchmark and methodology

Measure Smith-Waterman execution time and Python-tracked peak memory for
100, 500, 1,000, and 2,000 bp identical sequences:

```powershell
python -m src.benchmark.benchmark
```

The runner times three calls at each size and measures peak traced memory in
a separate call. It does not measure native allocations or GPU performance.
See [docs/week1_benchmark.md](docs/week1_benchmark.md) for the Week 1 machine
measurements, and [docs/performance.md](docs/performance.md) for the earlier
optimization comparison and methodology.

The score-only CUDA implementation and its reusable buffers are described in
[docs/gpu_memory_optimization.md](docs/gpu_memory_optimization.md). For
separate CPU, transfer, kernel, individual, and batch timings, see
[docs/benchmark_results.md](docs/benchmark_results.md).

## Concurrent CUDA pipeline

The integrated `genomic_aligner` service can overlap FASTA/FASTQ batch
preparation with CUDA Smith-Waterman execution using a dedicated Numba stream:

```python
from genomic_aligner.alignment.service import AlignmentService

service = AlignmentService(backend="gpu", batch_size=128)
results = service.align_file_concurrent("data/sample.fastq", "ACGTACGT")
```

This mode requires a working CUDA device and preserves full CPU-baseline
alignment results. Run the sequential-versus-concurrent throughput benchmark
with `python -m genomic_aligner.benchmarks.concurrent_pipeline_benchmark`.
See [docs/concurrent_gpu_execution.md](docs/concurrent_gpu_execution.md) for
scheduling and error behavior, and
[docs/throughput_benchmarks.md](docs/throughput_benchmarks.md) for measurement
methodology and the current hardware verification status.

## Known limitations and next steps

- Smith-Waterman uses O(m x n) time and space. The full score matrix is kept
  for traceback, making long pairwise alignments memory intensive.
- FASTQ quality values are checked but do not influence alignment scores.
- IUPAC symbols are compared literally; ambiguity compatibility is not yet
  modeled.
- The readers and alignment service run on the CPU. A standalone CUDA
  score-only Smith-Waterman API is available, but requires a working CUDA
  environment; actual GPU execution and performance still need hardware
  verification.

Potential follow-up work includes a traceback strategy with lower memory use,
quality-aware or ambiguity-aware scoring, and verification of GPU execution
and throughput on a CUDA-enabled host.

The sample FASTA and FASTQ files are small synthetic examples. Do not commit
large genomic datasets or private biological data.
