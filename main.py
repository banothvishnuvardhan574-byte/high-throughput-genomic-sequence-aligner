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
    parser.add_argument(
        "--orchestrate",
        action="store_true",
        help="Use the Week 3 CPU/GPU orchestrated pipeline.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of CPU worker threads for orchestrated mode (default: 4).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Batch size for GPU/orchestrated execution (default: 128).",
    )
    parser.add_argument(
        "--use-index",
        action="store_true",
        help="Enable FM-Index candidate filtering in orchestrated mode.",
    )
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="Display the live Rich terminal dashboard during orchestrated alignment.",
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
        if args.orchestrate or args.dashboard or args.use_index:
            from genomic_aligner.dashboard import PipelineDashboard
            from genomic_aligner.orchestration import OrchestratedAligner, OrchestrationConfig

            cfg = OrchestrationConfig(
                backend=args.backend,
                cpu_workers=args.workers,
                batch_size=args.batch_size,
                method=args.method,
                chunk_size=args.chunk_size,
                scoring=scoring,
                use_index=args.use_index,
            )
            aligner = OrchestratedAligner(cfg)
            if args.dashboard:
                with PipelineDashboard(
                    cpu_workers=cfg.cpu_workers,
                    indexing_enabled=cfg.use_index,
                ) as dash:
                    for result in aligner.iter_align(
                        args.input,
                        args.reference,
                        file_format=args.file_format,
                        dashboard=dash,
                    ):
                        print(json.dumps(result.to_dict(), sort_keys=True))
            else:
                for result in aligner.iter_align(
                    args.input,
                    args.reference,
                    file_format=args.file_format,
                ):
                    print(json.dumps(result.to_dict(), sort_keys=True))
            return 0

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
