from __future__ import annotations

import pytest

from consolidation import consolidate_extractions
from schemas import ChunkExtraction, Claim, Topic


class MapEmbedder:
    def __init__(self, mapping):
        self.mapping = mapping
        self.calls = 0

    def encode_batch(self, texts):
        self.calls += 1
        return [self.mapping.get(text, [0.0, 1.0]) for text in texts]


def _extraction(chunk_id, claim_text, evidence=None, topic="Sleep"):
    return ChunkExtraction(
        chunk_id=chunk_id,
        topics=[
            Topic(
                name=topic,
                claims=[
                    Claim(
                        text=claim_text,
                        evidence=evidence if evidence is not None else claim_text,
                        chunk_id=chunk_id,
                    )
                ],
            )
        ],
    )


def test_semantic_dedup_merges_paraphrased_claims_and_preserves_evidence():
    left = "Sleep is important."
    right = "Getting rest is essential."
    embedder = MapEmbedder({left: [1.0, 0.0], right: [1.0, 0.0]})
    decisions = []
    knowledge, stats = consolidate_extractions(
        [
            _extraction(1, left, "Sleep is important."),
            _extraction(2, right, "Getting rest is essential."),
        ],
        semantic_matcher=embedder,
        decisions=decisions,
    )
    claims = knowledge.topics[0].claims
    assert len(claims) == 1
    assert stats["semantic_merged_claims"] == 1
    claim = claims[0]
    assert claim.dedup_method == "semantic"
    assert {1, 2}.issubset(set(claim.source_chunk_ids))
    all_evidence = [claim.evidence, *claim.additional_evidence]
    assert "Sleep is important." in all_evidence
    assert "Getting rest is essential." in all_evidence
    assert decisions and decisions[0]["method"] == "semantic"


def test_semantic_dedup_does_not_merge_conflicting_numbers():
    left = "Task switching reduces productivity by 60%."
    right = "Task switching reduces productivity by 40%."
    embedder = MapEmbedder({left: [1.0, 0.0], right: [1.0, 0.0]})
    decisions = []
    knowledge, stats = consolidate_extractions(
        [_extraction(1, left), _extraction(2, right)],
        semantic_matcher=embedder,
        decisions=decisions,
    )
    claims = knowledge.topics[0].claims
    assert len(claims) == 2
    assert stats["conflict_blocked_merges"] >= 1
    assert any("numerical" in reason for d in decisions for reason in d["conflict_reasons"])


def test_semantic_dedup_does_not_merge_negation_differences():
    left = "Sleep is important."
    right = "Sleep is not important."
    embedder = MapEmbedder({left: [1.0, 0.0], right: [1.0, 0.0]})
    knowledge, stats = consolidate_extractions(
        [_extraction(1, left), _extraction(2, right)],
        semantic_matcher=embedder,
    )
    assert len(knowledge.topics[0].claims) == 2
    assert stats["conflict_blocked_merges"] >= 1


def test_semantic_dedup_does_not_merge_different_entities_or_qualifiers():
    embedder = MapEmbedder(
        {
            "Dr. Smith recommends sleep.": [1.0, 0.0],
            "Dr. Jones recommends sleep.": [1.0, 0.0],
            "Sleep at least seven hours.": [0.0, 1.0],
            "Sleep no more than seven hours.": [0.0, 1.0],
        }
    )
    knowledge, _ = consolidate_extractions(
        [
            _extraction(1, "Dr. Smith recommends sleep."),
            _extraction(2, "Dr. Jones recommends sleep."),
        ],
        semantic_matcher=embedder,
    )
    assert len(knowledge.topics[0].claims) == 2

    knowledge2, _ = consolidate_extractions(
        [
            _extraction(1, "Sleep at least seven hours."),
            _extraction(2, "Sleep no more than seven hours."),
        ],
        semantic_matcher=embedder,
        semantic_high_threshold=0.92,
        semantic_review_threshold=0.80,
    )
    assert len(knowledge2.topics[0].claims) == 2


def test_ambiguous_semantic_candidates_use_llm_verifier():
    left = "Exercise improves mood."
    right = "Physical activity can lift mood."
    embedder = MapEmbedder({left: [1.0, 0.0], right: [0.85, 0.5267826876]})
    calls = []

    def verifier(a, b):
        calls.append((a, b))
        return {"relation": "equivalent"}

    knowledge, stats = consolidate_extractions(
        [_extraction(1, left), _extraction(2, right)],
        semantic_matcher=embedder,
        llm_verifier=verifier,
        semantic_high_threshold=0.92,
        semantic_review_threshold=0.80,
    )
    assert len(knowledge.topics[0].claims) == 1
    assert stats["llm_verified_merges"] == 1
    assert calls


def test_complementary_claims_are_grouped_but_not_merged():
    left = "Exercise improves mood."
    right = "Exercise also improves sleep quality."
    embedder = MapEmbedder({left: [1.0, 0.0], right: [0.85, 0.5267826876]})
    knowledge, stats = consolidate_extractions(
        [_extraction(1, left), _extraction(2, right)],
        semantic_matcher=embedder,
        llm_verifier=lambda a, b: {"relation": "complementary"},
        semantic_high_threshold=0.92,
        semantic_review_threshold=0.80,
    )
    assert len(knowledge.topics[0].claims) == 2
    assert stats["complementary_claims"] == 1


def test_embedding_failure_falls_back_to_lexical_matching():
    class BrokenEmbedder:
        def encode_batch(self, texts):
            raise RuntimeError("embedding backend down")

    knowledge, stats = consolidate_extractions(
        [_extraction(1, "Focus is a skill."), _extraction(2, "Focus is a skill.")],
        semantic_matcher=BrokenEmbedder(),
    )
    assert len(knowledge.topics[0].claims) == 1
    assert stats["semantic_embedding_errors"] == 1


def test_invalid_semantic_thresholds_rejected():
    with pytest.raises(ValueError):
        consolidate_extractions(
            [_extraction(1, "A claim.")],
            semantic_matcher=MapEmbedder({}),
            semantic_high_threshold=0.5,
            semantic_review_threshold=0.8,
        )
