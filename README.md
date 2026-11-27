# High-Throughput Genomic Sequence Aligner

Day 1 establishes the Python project structure, runtime check, logging, and
setup tests. FASTA/FASTQ parsing is the next milestone.

## Requirements

- Python 3.11 or newer
- pip

## Setup on Windows (PowerShell)

From the project directory:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks activation, allow scripts for the current process with
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate
the environment again.

## Run

```powershell
python main.py
```

Expected output:

```text
============================================================
High-Throughput Genomic Sequence Aligner
============================================================
Python version : 3.11.x

Project initialization successful.
Next milestone: FASTA/FASTQ input parsing (Day 2/3).
```

The reported version reflects the interpreter that is actually running, so
it may differ from `3.11.x` when using a newer supported Python release.
Application logs are written to `logs/aligner.log`.

## Run tests

```powershell
python -m pytest -v
```
