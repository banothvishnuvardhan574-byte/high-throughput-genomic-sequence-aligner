# High-Throughput Genomic Sequence Aligner

[![Tests](https://github.com/banothvishnuvardhan574-byte/high-throughput-genomic-sequence-aligner/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/banothvishnuvardhan574-byte/high-throughput-genomic-sequence-aligner/actions/workflows/tests.yml)

Day 1 sets up the Python environment and provides a basic reader for FASTA and
FASTQ sequence files. The included sample data is synthetic and contains no
patient information.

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

## Run tests

```powershell
python -m pytest -v
```

The sample FASTA and FASTQ files are small synthetic examples. Do not commit
large genomic datasets or private biological data.
