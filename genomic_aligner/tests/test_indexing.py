"""Comprehensive tests for BWT, FM-Index, candidate filtering, and orchestration integration."""

from __future__ import annotations

from pathlib import Path

import pytest

from genomic_aligner.alignment.service import AlignmentService
from genomic_aligner.alignment.smith_waterman import smith_waterman
from genomic_aligner.indexing import (
    CandidateFilter,
    CandidateFilterConfig,
    FMIndex,
    burrows_wheeler_transform,
    inverse_bwt,
)
from genomic_aligner.orchestration import OrchestratedAligner, OrchestrationConfig


def test_bwt_and_inverse_bwt_roundtrip() -> None:
    for seq in ("ACGTACGT", "BANANA", "A", "TTTTGGGGCCCCAAAA", "ACGTNACGT"):
        bwt, sa = burrows_wheeler_transform(seq)
        assert len(bwt) == len(seq) + 1
        assert len(sa) == len(seq) + 1
        assert inverse_bwt(bwt) == seq


def test_bwt_edge_cases_and_validation() -> None:
    with pytest.raises(ValueError, match="empty"):
        burrows_wheeler_transform("")
    with pytest.raises(ValueError, match="sentinel"):
        burrows_wheeler_transform("ACGT$ACGT")
    with pytest.raises(ValueError, match="empty"):
        inverse_bwt("")
    with pytest.raises(ValueError, match="exactly one sentinel"):
        inverse_bwt("ACGT")


def test_fm_index_rank_backward_search_and_locate() -> None:
    ref = "ACGTACGTGGGGACGT"
    idx = FMIndex(ref, checkpoint_interval=4)

    assert idx.count("ACGT") == 3
    assert idx.locate("ACGT") == [0, 4, 12]
    assert idx.locate("GGGG") == [8]
    assert idx.locate("TTTT") == []
    assert idx.backward_search("") == (0, 0)
    assert idx.rank("A", 0) == 0
    assert idx.rank("A", idx.length) == 3


def test_fm_index_repeated_and_ambiguous_sequences() -> None:
    ref = "ACGT" * 10 + "NNNN" + "ACGT" * 5
    idx = FMIndex(ref, checkpoint_interval=8)
    positions = idx.locate("ACGTACGT")
    assert len(positions) == 13
    assert idx.locate("NNNN") == [40]


def test_candidate_filter_intervals_and_limits() -> None:
    ref = "TTTT" * 10 + "ACGTACGTACGTACGT" + "GGGG" * 10 + "ACGTACGTACGTACGT"
    idx = FMIndex(ref)
    cfg = CandidateFilterConfig(seed_length=8, step=4, padding=4, max_candidates=1)
    cf = CandidateFilter(idx, cfg)

    cands = cf.find_candidates("ACGTACGTACGTACGT")
    assert len(cands) == 1
    assert cands[0].start <= 40 and cands[0].end >= 56

    # Query shorter than seed_length falls back to full reference interval
    short_cands = cf.find_candidates("ACGT")
    assert len(short_cands) == 1
    assert short_cands[0].start == 0 and short_cands[0].end == len(ref)

    # Empty query returns no candidates
    assert cf.find_candidates("") == []

    # Ambiguous seeds containing N are skipped by default
    assert cf.find_candidates("NNNNNNNNNNNN") == []


def test_indexed_smith_waterman_preserves_reference_coordinates() -> None:
    ref = "TTTT" * 15 + "ACGTACGTACGT" + "GGGG" * 15
    query = "ACGTACGTACGT"
    idx = FMIndex(ref)
    cf = CandidateFilter(idx, CandidateFilterConfig(seed_length=8, step=4, padding=8))
    cands = cf.find_candidates(query)
    assert len(cands) == 1

    cand = cands[0]
    sub_res = smith_waterman(query, ref[cand.start : cand.end])
    full_res = smith_waterman(query, ref)

    assert sub_res.score == full_res.score
    assert sub_res.start2 + cand.start == full_res.start2
    assert sub_res.end2 + cand.start == full_res.end2


def test_orchestration_with_optional_indexing_matches_unindexed(tmp_path: Path) -> None:
    ref_seq = "TTTT" * 20 + "ACGTACGTACGTACGT" + "GGGG" * 20
    fasta = tmp_path / "reads.fasta"
    fasta.write_text(
        ">r1\nACGTACGTACGTACGT\n>r2\nTTACGTACGTACGTAA\n",
        encoding="utf-8",
    )

    cfg_indexed = OrchestrationConfig(
        backend="cpu",
        cpu_workers=2,
        batch_size=2,
        use_index=True,
        candidate_filter_config=CandidateFilterConfig(seed_length=8, step=4, padding=8),
    )
    indexed_results, _ = OrchestratedAligner(cfg_indexed).align_file(fasta, ref_seq)
    baseline_results = AlignmentService(backend="cpu").align_file(fasta, ref_seq)

    assert indexed_results == baseline_results


def test_short_reference_indexed_matches_unindexed(tmp_path: Path) -> None:
    fasta = tmp_path / "sample.fasta"
    fasta.write_text(
        ">s1\nATGCGTACGTAGCTAGCTAG\n>s2\nATGCGTACGTAGCTTGCTAG\n",
        encoding="utf-8",
    )
    short_ref = "ACGTACGT"  # len 8 < default seed_length 12
    cfg_indexed = OrchestrationConfig(backend="cpu", use_index=True)
    indexed_results, _ = OrchestratedAligner(cfg_indexed).align_file(fasta, short_ref)
    baseline_results = AlignmentService(backend="cpu").align_file(fasta, short_ref)

    assert indexed_results == baseline_results
    assert all(r.score > 0 for r in indexed_results)
