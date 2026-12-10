"""Command-line entry point for reading sample sequence files."""

import argparse
from pathlib import Path

from src.config import DATA_DIR
from src.environment_check import check_python_version
from src.logger import get_logger
from src.sequence_reader import read_sequences


def main() -> None:
    """Read and print the records from a FASTA or FASTQ file."""
    check_python_version()
    parser = argparse.ArgumentParser(description="Read a FASTA or FASTQ file.")
    parser.add_argument(
        "file",
        nargs="?",
        type=Path,
        default=DATA_DIR / "sample.fasta",
        help="input file (.fasta, .fa, .fastq, or .fq)",
    )
    file_path = parser.parse_args().file
    try:
        sequences = read_sequences(file_path)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print("GENOMIC SEQUENCE ALIGNER")
    print("------------------------")
    for item in sequences:
        print("ID:", item["id"])
        print("Sequence:", item["sequence"])
        print("Length:", item["length"])
        print("------------------------")

    get_logger().info("Read %d sequences from %s", len(sequences), file_path)


if __name__ == "__main__":
    main()
