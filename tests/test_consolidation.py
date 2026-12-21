from __future__ import annotations

from consolidation import consolidate_extractions
from schemas import ChunkExtraction, Claim, Quote, Resource, Topic


def test_duplicate_topics_and_similar_claims_are_merged():
    extraction_a = ChunkExtraction(
        chunk_id=1,
        topics=[
            Topic(
                name="Task switching",
                explanation="Switching tasks costs time.",
                claims=[
                    Claim(
                        text="Multitasking reduces productivity.",
                        evidence="Multitasking reduces productivity.",
                        timestamp=1.0,
                        chunk_id=1,
                    )
                ],
            )
        ],
    )
    extraction_b = ChunkExtraction(
        chunk_id=2,
        topics=[
            Topic(
                name="Task-switching",
                explanation="Switching attention has a cost.",
                claims=[
                    Claim(
                        text="Multitasking can reduce productivity.",
                        evidence="Multitasking can reduce productivity.",
                        timestamp=12.0,
                        chunk_id=2,
                    )
                ],
            )
        ],
    )

    knowledge, stats = consolidate_extractions([extraction_a, extraction_b])
    assert len(knowledge.topics) == 1
    assert len(knowledge.topics[0].claims) == 1
    assert stats["merged_duplicate_claims"] == 1
    assert set(knowledge.topics[0].claims[0].source_chunk_ids) == {1, 2}


def test_conflicting_numerical_claims_remain_separate():
    extraction_a = ChunkExtraction(
        chunk_id=1,
        topics=[
            Topic(
                name="Task switching",
                claims=[
                    Claim(
                        text="Task switching reduces productivity by 60%.",
                        evidence="reduces productivity by 60%",
                        chunk_id=1,
                    )
                ],
            )
        ],
    )
    extraction_b = ChunkExtraction(
        chunk_id=2,
        topics=[
            Topic(
                name="Task switching",
                claims=[
                    Claim(
                        text="Task switching reduces productivity by 40%.",
                        evidence="reduces productivity by 40%",
                        chunk_id=2,
                    )
                ],
            )
        ],
    )

    knowledge, _ = consolidate_extractions([extraction_a, extraction_b])
    claim_texts = [claim.text for claim in knowledge.topics[0].claims]
    assert any("60%" in text for text in claim_texts)
    assert any("40%" in text for text in claim_texts)
    assert len(claim_texts) == 2


def test_evidence_and_timestamps_preserved_when_merging_duplicate_claims():
    extraction_a = ChunkExtraction(
        chunk_id=1,
        topics=[
            Topic(
                name="Focus",
                claims=[
                    Claim(
                        text="Focus is a skill.",
                        evidence="Focus is a skill.",
                        timestamp=1.0,
                        chunk_id=1,
                    )
                ],
            )
        ],
    )
    extraction_b = ChunkExtraction(
        chunk_id=2,
        topics=[
            Topic(
                name="Focus",
                claims=[
                    Claim(
                        text="Focus is a skill.",
                        evidence="Focus is a skill that you can train.",
                        timestamp=12.0,
                        chunk_id=2,
                    )
                ],
            )
        ],
    )

    knowledge, _ = consolidate_extractions([extraction_a, extraction_b])
    claim = knowledge.topics[0].claims[0]
    all_evidence = [claim.evidence, *claim.additional_evidence]
    assert any("Focus is a skill." in item for item in all_evidence)
    assert any("train" in item for item in all_evidence)
    assert 1 in claim.source_chunk_ids and 2 in claim.source_chunk_ids
    assert claim.timestamp == 1.0
    assert 12.0 in claim.source_timestamps


def test_entity_normalization_merges_titles_and_case_variants():
    extraction = ChunkExtraction(
        chunk_id=1,
        topics=[],
        people=["Dr. Sahar Yousef", "Sahar Yousef", "Dr Sahar Yousef"],
        resources=[
            Resource(name="Deep Work", type="book", chunk_id=1),
            Resource(name="deep work", type="book", chunk_id=1),
        ],
        urls=["https://example.com/", "https://EXAMPLE.com/"],
        quotes=[
            Quote(text="Focus is a skill.", chunk_id=1),
            Quote(text="Focus is a skill.", chunk_id=1),
        ],
    )

    knowledge, _ = consolidate_extractions([extraction])
    assert knowledge.people == ["Dr. Sahar Yousef"]
    assert len(knowledge.resources) == 1
    assert len(knowledge.urls) == 1
    assert len(knowledge.quotes) == 1


def test_all_chunks_contribute_unique_claims():
    extractions = [
        ChunkExtraction(
            chunk_id=index,
            topics=[
                Topic(
                    name=f"Topic {index}",
                    claims=[
                        Claim(
                            text=f"Unique fact number {index}",
                            evidence=f"Unique fact number {index}",
                            chunk_id=index,
                        )
                    ],
                )
            ],
        )
        for index in range(1, 6)
    ]

    knowledge, _ = consolidate_extractions(extractions)
    assert len(knowledge.topics) == 5
    assert sum(len(topic.claims) for topic in knowledge.topics) == 5
