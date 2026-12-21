from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Callable

TIMESTAMP_RE = re.compile(
    r"^\[(?P<start>\d+(?:\.\d+)?)\s*-->\s*(?P<end>\d+(?:\.\d+)?)\]\s*(?P<text>.*)$"
)
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class TranscriptSegment:
    start: float | None
    end: float | None
    text: str

    @property
    def formatted(self) -> str:
        if self.start is not None and self.end is not None:
            return f"[{self.start:.2f} --> {self.end:.2f}] {self.text}"
        return self.text


@dataclass
class TranscriptChunk:
    chunk_id: int
    start_time: float
    end_time: float
    text: str
    token_count: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "chunk_id": self.chunk_id,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "token_count": self.token_count,
            "text": self.text,
        }


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def count_tokens(text: str, token_counter: Callable[[str], int] | None = None) -> int:
    if not text:
        return 0
    if token_counter is not None:
        try:
            value = int(token_counter(text))
            return max(0, value)
        except Exception:
            pass
    return estimate_tokens(text)


def _split_plain_text(text: str) -> list[TranscriptSegment]:
    segments: list[TranscriptSegment] = []

    for paragraph in re.split(r"\n\s*\n", text.strip()):
        paragraph = paragraph.strip()
        if not paragraph:
            continue

        sentences = [
            part.strip()
            for part in SENTENCE_RE.split(paragraph)
            if part.strip()
        ]

        if not sentences:
            sentences = [paragraph]

        for sentence in sentences:
            segments.append(TranscriptSegment(None, None, sentence))

    return segments


def parse_transcript(transcript: str) -> list[TranscriptSegment]:
    transcript = transcript.strip()
    if not transcript:
        return []

    segments: list[TranscriptSegment] = []
    saw_timestamp = False

    for raw_line in transcript.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        match = TIMESTAMP_RE.match(line)

        if match:
            saw_timestamp = True
            segments.append(
                TranscriptSegment(
                    start=float(match.group("start")),
                    end=float(match.group("end")),
                    text=match.group("text").strip(),
                )
            )
        elif saw_timestamp and segments:
            if segments[-1].text:
                segments[-1].text = f"{segments[-1].text} {line}".strip()
            else:
                segments[-1].text = line

    if saw_timestamp:
        return [segment for segment in segments if segment.text]

    return _split_plain_text(transcript)


def _split_oversized_segment(
    segment: TranscriptSegment,
    max_tokens: int,
    token_counter: Callable[[str], int] | None,
) -> list[TranscriptSegment]:
    if count_tokens(segment.formatted, token_counter) <= max_tokens:
        return [segment]

    sentences = [
        part.strip()
        for part in SENTENCE_RE.split(segment.text)
        if part.strip()
    ]

    if len(sentences) <= 1:
        sentences = segment.text.split()

    pieces: list[TranscriptSegment] = []
    current_words: list[str] = []

    def flush() -> None:
        if not current_words:
            return
        text = " ".join(current_words).strip()
        pieces.append(TranscriptSegment(segment.start, segment.end, text))
        current_words.clear()

    for unit in sentences:
        for word in unit.split():
            candidate = " ".join(current_words + [word])
            if current_words and count_tokens(candidate, token_counter) > max_tokens:
                flush()
            current_words.append(word)

    flush()

    return pieces or [segment]


def _expand_segments(
    segments: list[TranscriptSegment],
    max_tokens: int,
    token_counter: Callable[[str], int] | None,
) -> list[TranscriptSegment]:
    expanded: list[TranscriptSegment] = []

    for segment in segments:
        expanded.extend(
            _split_oversized_segment(segment, max_tokens, token_counter)
        )

    return expanded


def chunk_transcript(
    transcript: str,
    *,
    max_tokens: int = 2500,
    overlap_tokens: int = 150,
    token_counter: Callable[[str], int] | None = None,
    context_tokens: int | None = None,
    reserved_tokens: int = 0,
) -> list[TranscriptChunk]:
    if max_tokens <= 0:
        raise ValueError("max_tokens must be greater than 0.")

    if overlap_tokens < 0:
        raise ValueError("overlap_tokens must be >= 0.")

    if overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must be smaller than max_tokens.")

    if context_tokens is not None:
        available = context_tokens - reserved_tokens
        if available <= 64:
            raise ValueError(
                "Model context window is too small for input after reserving output tokens."
            )
        if max_tokens > available:
            max_tokens = available

    segments = parse_transcript(transcript)
    if not segments:
        return []

    segments = _expand_segments(segments, max_tokens, token_counter)
    token_counts = [
        count_tokens(segment.formatted, token_counter)
        for segment in segments
    ]

    chunks: list[TranscriptChunk] = []
    index = 0
    total = len(segments)
    chunk_id = 1

    while index < total:
        end = index
        used_tokens = 0

        while end < total and (
            end == index or used_tokens + token_counts[end] <= max_tokens
        ):
            used_tokens += token_counts[end]
            end += 1

        selected = segments[index:end]
        text = "\n".join(segment.formatted for segment in selected)

        start_time = next(
            (segment.start for segment in selected if segment.start is not None),
            0.0,
        )
        end_time = next(
            (
                segment.end
                for segment in reversed(selected)
                if segment.end is not None
            ),
            start_time,
        )

        chunks.append(
            TranscriptChunk(
                chunk_id=chunk_id,
                start_time=float(start_time or 0.0),
                end_time=float(end_time or start_time or 0.0),
                text=text,
                token_count=count_tokens(text, token_counter),
            )
        )
        chunk_id += 1

        if end >= total:
            break

        next_index = end

        if overlap_tokens > 0 and end - index > 1:
            suffix_tokens = 0
            candidate = end

            while candidate > index + 1:
                added = token_counts[candidate - 1]
                if suffix_tokens + added > overlap_tokens:
                    break
                suffix_tokens += added
                candidate -= 1

            if candidate < end:
                next_index = candidate

        if next_index <= index:
            next_index = index + 1

        index = next_index

    return chunks


def chunk_transcript_for_context(
    transcript: str,
    *,
    max_tokens: int,
    overlap_tokens: int,
    token_counter: Callable[[str], int] | None,
    context_tokens: int,
    extraction_max_tokens: int,
    prompt_reserve_tokens: int = 512,
) -> list[TranscriptChunk]:
    reserved = extraction_max_tokens + prompt_reserve_tokens
    return chunk_transcript(
        transcript,
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
        token_counter=token_counter,
        context_tokens=context_tokens,
        reserved_tokens=reserved,
    )
