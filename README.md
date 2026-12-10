# High-Throughput Genomic Sequence Aligner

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

## Read sample sequences

```powershell
python -m src.main
```

The default input is `data/sample.fasta`. Pass a FASTA or FASTQ file path to
read a different file:

```powershell
python -m src.main data/sample.fastq
```

Supported extensions are `.fasta`, `.fa`, `.fastq`, and `.fq`. The reader
returns each record's identifier, sequence, and length. Application logs are
written to `logs/aligner.log`.

## Run tests

```powershell
python -m pytest -v
```

The sample FASTA and FASTQ files are small synthetic examples. Do not commit
large genomic datasets or private biological data.
