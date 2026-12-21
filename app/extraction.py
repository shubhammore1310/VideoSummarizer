from __future__ import annotations

import json
import logging
from typing import Any, Callable

from pydantic import ValidationError

from chunking import TranscriptChunk
from schemas import ChunkExtraction


logger = logging.getLogger(__name__)


EXTRACTION_SYSTEM_PROMPT = """You extract structured, source-grounded knowledge from one chunk of a video transcript.

Return ONLY a single valid JSON object. Do not use markdown fences. Do not add commentary.
Use exactly this structure:

{
  "chunk_id": 1,
  "start_time": 0.0,
  "end_time": 120.0,
  "topics": [
    {
      "name": "Topic name",
      "explanation": "Clear explanation of what is discussed and why it matters.",
      "claims": [
        {
          "text": "Specific claim stated in the chunk.",
          "evidence": "Exact supporting transcript excerpt",
          "timestamp": 45.2,
          "attribution": "speaker",
          "claim_type": "scientific_claim"
        }
      ],
      "examples": ["Meaningful example from the transcript"],
      "methods": ["Method, study design, procedure, intervention, or measurement explicitly described"],
      "recommendations": [
        {
          "text": "Actionable recommendation explicitly made in the transcript",
          "recommendation_type": "method|habit|tool|action|behavior|practice|other",
          "evidence": "Exact supporting transcript excerpt when available",
          "timestamp": 45.2
        }
      ],
      "limitations": ["Limitation, caveat, uncertainty, or weakness explicitly discussed"]
    }
  ],
  "quotes": [
    {"text": "Exact verbatim quotation", "timestamp": 45.2, "speaker": null}
  ],
  "people": ["Name explicitly mentioned"],
  "resources": [
    {"name": "Book, paper, tool, website, or organization", "type": "book", "context": "How it was mentioned"}
  ],
  "urls": ["https://example.com"]
}

Rules:
1. Use ONLY information explicitly present in the provided transcript chunk.
2. Never invent facts, numbers, names, quotations, resources, or URLs.
3. Preserve numerical values, names, and technical terms exactly. Do not silently correct uncertain names or terms.
4. Every claim's `evidence` must be a verbatim excerpt from the transcript chunk that supports the claim.
5. Use the transcript line timestamp nearest the evidence for `timestamp`; if unavailable use the chunk start_time.
6. `claim_type` must describe the claim: fact, scientific_claim, statistic, opinion, anecdote, recommendation, definition, limitation, method, or other.
7. `attribution` should be "speaker" unless the transcript explicitly attributes the claim to someone else. Preserve research findings as speaker-reported unless independently verified in the transcript.
8. `quotes` must contain ONLY exact verbatim quotations. For `speaker`, use a name only if explicitly identified in the transcript; otherwise use null. If no exact quotation exists, return [].
9. Exclude filler words, greetings, advertisements, sponsor reads, and subscription requests.
10. Extract meaningful topics with explanations, examples, methods, recommendations, and limitations when present. `examples`, `methods`, and `limitations` must be arrays of strings (not objects). For recommendations, use objects with `text`, `recommendation_type`, `evidence`, and `timestamp`; legacy string recommendations are also accepted and normalized.
11. For scientific claims/statistics, preserve study duration, participant details, intervention details, outcome measurements, numerical results, and limitations only when explicitly present. Never overstate findings.
12. `people` must contain only PERSON names explicitly mentioned in the transcript. Never include the video uploader, channel, website, or metadata as a person.
13. `resources` must be explicitly mentioned with an accurate category: person, organization, channel, tool, book, paper, website, or resource. Do not classify general concepts as books or tools.
14. If a list has no content, use [].
15. Return JSON only.
"""


class ExtractionError(RuntimeError):
    pass


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).split()).strip()


def strip_json_wrapper(raw: str) -> str:
    text = (raw or "").strip()

    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    start = text.find("{")
    end = text.rfind("}")

    if start != -1 and end != -1 and end >= start:
        return text[start : end + 1].strip()

    return text


def parse_json_object(raw: str) -> dict[str, Any]:
    candidate = strip_json_wrapper(raw)

    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ExtractionError(f"Malformed JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise ExtractionError("JSON response must be an object.")

    return data


def normalize_extraction(
    extraction: ChunkExtraction,
    chunk: TranscriptChunk,
) -> ChunkExtraction:
    extraction.chunk_id = chunk.chunk_id
    extraction.start_time = float(chunk.start_time)
    extraction.end_time = float(chunk.end_time)

    for topic in extraction.topics:
        topic.name = _clean_text(topic.name)
        topic.explanation = _clean_text(topic.explanation)
        topic.examples = [
            _clean_text(item) for item in topic.examples if _clean_text(item)
        ]
        topic.methods = [
            _clean_text(item) for item in getattr(topic, "methods", [])
            if _clean_text(item)
        ]
        normalized_recommendations = []
        for rec in topic.recommendations:
            rec.text = _clean_text(getattr(rec, "text", ""))
            rec.recommendation_type = (
                _clean_text(getattr(rec, "recommendation_type", "")) or "general"
            ).lower()
            rec.context = _clean_text(getattr(rec, "context", ""))
            rec.evidence = _clean_text(getattr(rec, "evidence", ""))
            if rec.timestamp is None:
                rec.timestamp = float(chunk.start_time)
            if rec.text:
                normalized_recommendations.append(rec)
        topic.recommendations = normalized_recommendations
        topic.limitations = [
            _clean_text(item) for item in getattr(topic, "limitations", [])
            if _clean_text(item)
        ]

        for claim in topic.claims:
            claim.text = _clean_text(claim.text)
            claim.evidence = _clean_text(claim.evidence)
            claim.attribution = _clean_text(claim.attribution) or "speaker"
            claim.claim_type = _clean_text(claim.claim_type) or "statement"
            claim.chunk_id = chunk.chunk_id

            if chunk.chunk_id not in claim.source_chunk_ids:
                claim.source_chunk_ids.append(chunk.chunk_id)

            if claim.timestamp is None:
                claim.timestamp = float(chunk.start_time)

            claim.additional_evidence = [
                _clean_text(item)
                for item in claim.additional_evidence
                if _clean_text(item)
            ]

        topic.claims = [claim for claim in topic.claims if claim.text]

    extraction.topics = [topic for topic in extraction.topics if topic.name]

    for quote in extraction.quotes:
        quote.text = _clean_text(quote.text)
        quote.chunk_id = chunk.chunk_id

        if chunk.chunk_id not in quote.source_chunk_ids:
            quote.source_chunk_ids.append(chunk.chunk_id)

        if quote.timestamp is None:
            quote.timestamp = float(chunk.start_time)

        if quote.speaker is not None:
            quote.speaker = _clean_text(quote.speaker) or None

    extraction.quotes = [quote for quote in extraction.quotes if quote.text]

    extraction.people = [
        _clean_text(person)
        for person in extraction.people
        if _clean_text(person)
    ]

    for resource in extraction.resources:
        resource.name = _clean_text(resource.name)
        resource.type = _clean_text(resource.type) or "resource"
        resource.context = _clean_text(resource.context)
        resource.chunk_id = chunk.chunk_id

        if chunk.chunk_id not in resource.source_chunk_ids:
            resource.source_chunk_ids.append(chunk.chunk_id)

    extraction.resources = [
        resource for resource in extraction.resources if resource.name
    ]

    extraction.urls = [
        _clean_text(url).rstrip(".,);]")
        for url in extraction.urls
        if _clean_text(url)
    ]

    return extraction


def _format_metadata(metadata: dict[str, Any] | None) -> str:
    if not metadata:
        return ""

    lines = []
    for key, value in metadata.items():
        if value is None or value == "":
            continue
        lines.append(f"- {str(key).replace('_', ' ').title()}: {value}")

    if not lines:
        return ""

    return "\n".join(lines)


def build_extraction_user_prompt(
    chunk: TranscriptChunk,
    metadata: dict[str, Any] | None = None,
) -> str:
    parts = [
        f"Chunk ID: {chunk.chunk_id}",
        f"Start timestamp: {chunk.start_time:.2f}",
        f"End timestamp: {chunk.end_time:.2f}",
    ]

    metadata_block = _format_metadata(metadata)
    if metadata_block:
        parts.append("Video metadata:\n" + metadata_block)

    parts.append("Transcript chunk:\n" + chunk.text)
    parts.append(
        "Return the structured JSON extraction for this chunk. "
        "Include only facts supported by the transcript chunk."
    )

    return "\n\n".join(parts)


def extract_chunk(
    chat_fn: Callable[..., str],
    chunk: TranscriptChunk,
    metadata: dict[str, Any] | None = None,
    *,
    retries: int = 2,
    max_tokens: int = 2048,
    on_retry: Callable[[int, str], None] | None = None,
) -> ChunkExtraction:
    user_prompt = build_extraction_user_prompt(chunk, metadata)
    attempts = max(0, int(retries)) + 1
    last_error: Exception | None = None

    for attempt in range(1, attempts + 1):
        raw = ""

        try:
            raw = chat_fn(
                EXTRACTION_SYSTEM_PROMPT,
                user_prompt,
                max_tokens=max_tokens,
            )
            data = parse_json_object(raw)
            extraction = ChunkExtraction.model_validate(data)
            return normalize_extraction(extraction, chunk)
        except (ExtractionError, ValidationError, json.JSONDecodeError) as exc:
            last_error = exc
            error_message = str(exc)

            if attempt >= attempts:
                break

            if on_retry is not None:
                on_retry(attempt, error_message)

            logger.warning(
                "Chunk %d extraction attempt %d failed: %s. Retrying with corrective prompt.",
                chunk.chunk_id,
                attempt,
                error_message,
            )

            snippet = (raw or "")[:1200]
            user_prompt = (
                build_extraction_user_prompt(chunk, metadata)
                + "\n\nYour previous response was invalid JSON or did not match the required schema."
                + f"\nValidation error: {error_message}"
                + f"\nPrevious response (truncated):\n{snippet}"
                + "\n\nReturn ONLY a corrected, complete JSON object matching the schema. "
                "Do not include markdown fences or commentary."
            )

    raise ExtractionError(
        f"Failed to extract structured data for chunk {chunk.chunk_id} "
        f"after {attempts} attempt(s): {last_error}"
    )
