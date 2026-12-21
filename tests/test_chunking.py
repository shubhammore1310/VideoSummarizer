from __future__ import annotations

import pytest

from chunking import chunk_transcript, parse_transcript


def word_counter(text: str) -> int:
    return len(text.split())


def test_empty_transcript_returns_no_chunks():
    assert chunk_transcript("", token_counter=word_counter) == []


def test_short_transcript_is_single_chunk_without_timestamp():
    chunks = chunk_transcript(
        "One short sentence. Another short sentence.",
        max_tokens=50,
        overlap_tokens=5,
        token_counter=word_counter,
    )
    assert len(chunks) == 1
    assert chunks[0].chunk_id == 1
    assert chunks[0].start_time == 0.0
    assert "One short sentence." in chunks[0].text


def test_long_transcript_respects_token_budget_and_overlap():
    lines = []
    for index in range(20):
        lines.append(f"[{index}.00 --> {index + 1}.00] Sentence number {index} is here.")

    transcript = "\n".join(lines)
    chunks = chunk_transcript(
        transcript,
        max_tokens=16,
        overlap_tokens=8,
        token_counter=word_counter,
    )

    assert len(chunks) > 1
    assert all(chunk.token_count <= 16 for chunk in chunks)
    assert [chunk.chunk_id for chunk in chunks] == list(range(1, len(chunks) + 1))

    # Overlap should preserve at least one shared sentence line between adjacent chunks.
    first_lines = set(chunks[0].text.splitlines())
    second_lines = set(chunks[1].text.splitlines())
    assert first_lines & second_lines


def test_timestamps_are_preserved_and_ordered():
    transcript = "\n".join(
        f"[{index * 2:.2f} --> {(index + 1) * 2:.2f}] Line {index}." for index in range(10)
    )
    chunks = chunk_transcript(
        transcript,
        max_tokens=8,
        overlap_tokens=2,
        token_counter=word_counter,
    )
    assert chunks
    for chunk in chunks:
        assert f"[{chunk.start_time:.2f} --> {chunk.end_time:.2f}]" in chunk.text
        assert chunk.start_time <= chunk.end_time

    for previous, following in zip(chunks, chunks[1:]):
        assert following.start_time >= previous.start_time


def test_plain_text_sentence_boundaries_are_respected():
    text = (
        "First sentence stays intact. Second sentence stays intact. "
        "Third sentence stays intact."
    )
    chunks = chunk_transcript(
        text,
        max_tokens=8,
        overlap_tokens=0,
        token_counter=word_counter,
    )
    joined = " ".join(chunk.text for chunk in chunks)
    assert "First sentence stays intact." in joined
    assert "Third sentence stays intact." in joined
    for chunk in chunks:
        stripped = chunk.text.strip()
        assert stripped.endswith(".")


def test_invalid_chunk_configuration():
    with pytest.raises(ValueError):
        chunk_transcript("text", max_tokens=0, token_counter=word_counter)
    with pytest.raises(ValueError):
        chunk_transcript("text", max_tokens=10, overlap_tokens=-1, token_counter=word_counter)
    with pytest.raises(ValueError):
        chunk_transcript("text", max_tokens=10, overlap_tokens=10, token_counter=word_counter)


def test_context_validation_clamps_chunk_size():
    transcript = " ".join(f"word{i}" for i in range(100))
    chunks = chunk_transcript(
        transcript,
        max_tokens=1000,
        overlap_tokens=5,
        token_counter=word_counter,
        context_tokens=120,
        reserved_tokens=20,
    )
    assert chunks
    assert all(chunk.token_count <= 100 for chunk in chunks)


def test_parse_transcript_keeps_timestamped_lines():
    segments = parse_transcript("[0.00 --> 1.50] Hello world.\n[1.50 --> 3.00] Next line.")
    assert len(segments) == 2
    assert segments[0].start == 0.0
    assert segments[1].end == 3.0
    assert segments[0].formatted == "[0.00 --> 1.50] Hello world."
