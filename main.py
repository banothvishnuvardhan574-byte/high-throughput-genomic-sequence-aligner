"""Project entry point."""

from src.environment_check import check_python_version, get_python_version
from src.logger import get_logger


def main() -> None:
    """Validate the runtime and report successful project initialization."""
    check_python_version()
    logger = get_logger()

    print("=" * 60)
    print("High-Throughput Genomic Sequence Aligner")
    print("=" * 60)
    print(f"Python version : {get_python_version()}")
    print()
    print("Project initialization successful.")
    print("Next milestone: FASTA/FASTQ input parsing (Day 2/3).")
    logger.info("Project initialization successful.")


if __name__ == "__main__":
    main()
