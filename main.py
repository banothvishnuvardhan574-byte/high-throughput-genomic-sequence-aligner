"""Command-line entry point for the High-Throughput Genomic Sequence Aligner."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from genomic_aligner.alignment.service import AlignmentService
from genomic_aligner.alignment.smith_waterman import ScoringConfig
from genomic_aligner.ingestion.chunk_reader import DEFAULT_CHUNK_SIZE


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="High-Throughput Genomic Sequence Aligner (CPU pipeline)."
    )
    parser.add_argument(
        "file",
        nargs="?",
        type=Path,
        help="Legacy positional input file (.fasta, .fa, .fastq, or .fq).",
    )
    parser.add_argument(
        "--align-to",
        type=Path,
        help="Legacy option: align each input record to the single sequence in this file.",
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        help="Input FASTA or FASTQ file path.",
    )
    parser.add_argument(
        "-r",
        "--reference",
        type=str,
        help="Reference FASTA/FASTQ file path or raw DNA reference sequence.",
    )
    parser.add_argument(
        "--format",
        dest="file_format",
        choices=["fasta", "fastq"],
        default=None,
        help="Explicit input format (auto-detected from extension if omitted).",
    )
    parser.add_argument(
        "--method",
        choices=["streaming", "chunked", "mmap"],
        default="chunked",
        help="Ingestion method (default: chunked).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Chunk size in bytes for chunked/mmap ingestion (default: {DEFAULT_CHUNK_SIZE}).",
    )
    parser.add_argument(
        "--match",
        type=int,
        default=2,
        help="Smith-Waterman match score (default: 2).",
    )
    parser.add_argument(
        "--mismatch",
        type=int,
        default=-1,
        help="Smith-Waterman mismatch penalty (default: -1).",
    )
    parser.add_argument(
        "--gap",
        type=int,
        default=-2,
        help="Smith-Waterman gap penalty (default: -2).",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "cpu", "gpu"],
        default="auto",
        help="Execution backend: auto (GPU if available else CPU), cpu, or gpu (default: auto).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the genomic sequence aligner CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    # Legacy mode: no --input/--reference provided; delegate to src.main
    if args.input is None and args.reference is None:
        from src.main import main as legacy_main

        legacy_main()
        return 0

    if args.input is None:
        parser.error("--input is required when --reference is provided")
    if args.reference is None:
        parser.error("--reference is required when --input is provided")

    try:
        scoring = ScoringConfig(match=args.match, mismatch=args.mismatch, gap=args.gap)
        service = AlignmentService(
            scoring=scoring,
            method=args.method,
            chunk_size=args.chunk_size,
            backend=args.backend,
        )
        for count, result in enumerate(
            service.iter_align(
                args.input,
                args.reference,
                file_format=args.file_format,
            ),
            start=1,
        ):
            print(json.dumps(result.to_dict(), sort_keys=True))
            if count % 1000 == 0:
                print(f"Processed {count} records...", file=sys.stderr)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
