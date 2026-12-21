from __future__ import annotations

import json

import pytest

from chunking import TranscriptChunk
from extraction import (
    EXTRACTION_SYSTEM_PROMPT,
    ExtractionError,
    extract_chunk,
)
from grounding import validate_grounding
from schemas import ConsolidatedKnowledge, Claim, Quote, Topic


def chunk() -> TranscriptChunk:
    return TranscriptChunk(
        chunk_id=1,
        start_time=10.0,
        end_time=20.0,
        text=(
            "[10.00 --> 14.00] Multitasking reduces productivity by 60%.\n"
            "[14.00 --> 18.00] The speaker says: Focus is a skill.\n"
            "[18.00 --> 20.00] Use a timer to protect deep work."
        ),
    )


def valid_payload() -> dict:
    return {
        "chunk_id": 1,
        "start_time": 10.0,
        "end_time": 20.0,
        "topics": [
            {
                "name": "Task switching",
                "explanation": "Switching tasks costs productivity.",
                "claims": [
                    {
                        "text": "Multitasking reduces productivity by 60%.",
                        "evidence": "Multitasking reduces productivity by 60%.",
                        "timestamp": 10.0,
                        "attribution": "speaker",
                        "claim_type": "statistic",
                    }
                ],
                "examples": [],
                "recommendations": ["Use a timer to protect deep work."],
            }
        ],
        "quotes": [
            {"text": "Focus is a skill.", "timestamp": 14.0, "speaker": None}
        ],
        "people": ["Dr. Sahar Yousef"],
        "resources": [
            {"name": "Deep Work", "type": "book", "context": "Mentioned as a book."}
        ],
        "urls": ["https://example.com/resource"],
    }


def test_valid_json_extraction_and_normalization():
    payload = valid_payload()
    result = extract_chunk(
        lambda system, user, max_tokens: json.dumps(payload),
        chunk(),
        retries=0,
    )
    assert result.chunk_id == 1
    assert result.topics[0].name == "Task switching"
    claim = result.topics[0].claims[0]
    assert claim.text == "Multitasking reduces productivity by 60%."
    assert claim.chunk_id == 1
    assert claim.source_chunk_ids == [1]
    assert result.quotes[0].text == "Focus is a skill."


def test_malformed_json_is_retried_with_corrective_prompt():
    calls: list[tuple[str, str]] = []

    def chat(system, user, max_tokens):
        calls.append((system, user))
        if len(calls) == 1:
            return "this is not json"
        return json.dumps(valid_payload())

    result = extract_chunk(chat, chunk(), retries=1)
    assert len(calls) == 2
    assert "Validation error" in calls[1][1]
    assert result.topics


def test_missing_required_fields_are_retried_and_not_silently_accepted():
    calls: list[str] = []

    def chat(system, user, max_tokens):
        calls.append(user)
        if len(calls) == 1:
            return json.dumps({"chunk_id": 1, "start_time": 0, "end_time": 1})
        return json.dumps(valid_payload())

    result = extract_chunk(chat, chunk(), retries=1)
    assert len(calls) == 2
    assert result.topics[0].claims


def test_exhausted_retries_raise_error():
    with pytest.raises(ExtractionError):
        extract_chunk(
            lambda system, user, max_tokens: "not json",
            chunk(),
            retries=1,
        )


def test_fenced_json_is_parsed():
    raw = "```json\n" + json.dumps(valid_payload()) + "\n```"
    result = extract_chunk(
        lambda system, user, max_tokens: raw,
        chunk(),
        retries=0,
    )
    assert result.chunk_id == 1


def test_numerical_claim_and_evidence_preserved():
    result = extract_chunk(
        lambda system, user, max_tokens: json.dumps(valid_payload()),
        chunk(),
        retries=0,
    )
    claim = result.topics[0].claims[0]
    assert "60%" in claim.text
    assert "60%" in claim.evidence
    assert claim.timestamp == 10.0


def test_grounding_marks_supported_unsupported_and_unverified_quotes():
    transcript = chunk().text
    knowledge = ConsolidatedKnowledge(
        topics=[
            Topic(
                name="Test",
                claims=[
                    Claim(
                        text="Multitasking reduces productivity by 60%.",
                        evidence="Multitasking reduces productivity by 60%.",
                        timestamp=10.0,
                        chunk_id=1,
                    ),
                    Claim(
                        text="Productivity increases by 90%.",
                        evidence="Productivity increases by 90%.",
                        timestamp=11.0,
                        chunk_id=1,
                    ),
                    Claim(
                        text="Unsupported claim",
                        evidence="",
                        chunk_id=1,
                    ),
                ],
            )
        ],
        quotes=[
            Quote(text="Focus is a skill.", timestamp=14.0, chunk_id=1),
            Quote(text="This quote was invented.", timestamp=15.0, chunk_id=1),
        ],
    )
    report = validate_grounding(knowledge, transcript, strict_claims=False)
    summary = report["summary"]
    assert summary["claims_supported"] == 1
    assert summary["claims_unsupported"] == 2
    assert summary["quotes_verified"] == 1
    assert summary["quotes_unverified"] == 1
    assert report["supported_claims"][0]["chunk_id"] == 1
    assert report["unverified_quotes"][0]["text"] == "This quote was invented."
