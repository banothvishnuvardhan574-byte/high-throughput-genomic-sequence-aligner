"""Command-line entry point for reading sample sequence files."""

import argparse
import json
from pathlib import Path

from src.config import DATA_DIR
from src.environment_check import check_python_version
from src.ingestion.pipeline import iter_sequence_records
from src.logger import get_logger
from src.sequence_reader import read_sequences
from src.services.alignment_service import align_sequence_file


def main() -> None:
    """Read and print the records from a FASTA or FASTQ file."""
    check_python_version()
    parser = argparse.ArgumentParser(
        description="Read and locally align FASTA or FASTQ sequence files."
    )
    parser.add_argument(
        "file",
        nargs="?",
        type=Path,
        default=DATA_DIR / "sample.fasta",
        help="input file (.fasta, .fa, .fastq, or .fq)",
    )
    parser.add_argument(
        "--align-to",
        type=Path,
        help="align each input record to the single sequence in this file",
    )
    arguments = parser.parse_args()
    file_path = arguments.file
    try:
        if arguments.align_to is not None:
            reference_records = iter_sequence_records(arguments.align_to)
            reference = next(reference_records, None)
            if reference is None:
                raise ValueError("Reference file contains no sequence records")
            if next(reference_records, None) is not None:
                raise ValueError("Reference file must contain exactly one record")
            results = align_sequence_file(file_path, reference)
            print("ALIGNMENT RESULTS")
            print("-----------------")
            for result in results:
                print(json.dumps(result.to_dict(), sort_keys=True))
            get_logger().info(
                "Aligned sequences from %s to reference %s",
                file_path,
                reference["id"],
            )
            return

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
