from __future__ import annotations

import re
from typing import Any

from consolidation import claims_conflict, content_tokens, jaccard, normalize_whitespace
from quality import detect_overstatement
from schemas import Claim, ConsolidatedKnowledge, Quote


def _norm(text: str) -> str:
    cleaned = TIMESTAMP_MARKER_RE.sub(" ", text or "")
    return normalize_whitespace(cleaned)


def _numbers(text: str) -> set[str]:
    from consolidation import numeric_values

    return numeric_values(text)


def _claim_payload(claim: Claim) -> dict[str, Any]:
    return {
        "text": claim.text,
        "evidence": claim.evidence,
        "additional_evidence": list(claim.additional_evidence),
        "timestamp": claim.timestamp,
        "chunk_id": claim.chunk_id,
        "source_chunk_ids": list(claim.source_chunk_ids),
        "attribution": claim.attribution,
        "claim_type": claim.claim_type,
    }


def _quote_payload(quote: Quote) -> dict[str, Any]:
    return {
        "text": quote.text,
        "timestamp": quote.timestamp,
        "chunk_id": quote.chunk_id,
        "source_chunk_ids": list(quote.source_chunk_ids),
        "speaker": quote.speaker,
    }


def validate_grounding(
    knowledge: ConsolidatedKnowledge,
    transcript: str,
    *,
    strict_claims: bool = False,
) -> dict[str, Any]:
    transcript_norm = _norm(transcript)
    transcript_tokens = content_tokens(transcript)

    supported_claims: list[dict[str, Any]] = []
    unsupported_claims: list[dict[str, Any]] = []
    all_claims: list[Claim] = []

    for topic in knowledge.topics:
        for claim in topic.claims:
            all_claims.append(claim)
            evidence_items = [claim.evidence] + list(claim.additional_evidence)
            normalized_evidence = [
                _norm(item) for item in evidence_items if _norm(item)
            ]

            reason: str | None = None

            if not normalized_evidence:
                reason = "missing supporting evidence"
            elif not any(evidence in transcript_norm for evidence in normalized_evidence):
                reason = "evidence excerpt not found in transcript"
            else:
                claim_numbers = _numbers(claim.text)
                evidence_numbers: set[str] = set()
                for evidence in normalized_evidence:
                    evidence_numbers |= _numbers(evidence)

                if claim_numbers and not claim_numbers.issubset(evidence_numbers):
                    reason = "numeric value in claim is missing from supporting evidence"
                else:
                    strong_terms = detect_overstatement(
                        claim.text,
                        " ".join(normalized_evidence),
                    )
                    if strong_terms:
                        reason = (
                            "claim wording is stronger than supporting evidence: "
                            + ", ".join(strong_terms)
                        )
                    elif strict_claims:
                        support_score = jaccard(
                            content_tokens(claim.text),
                            content_tokens(" ".join(normalized_evidence)),
                        )
                        if support_score < 0.2:
                            reason = "claim has low lexical overlap with evidence"

            payload = _claim_payload(claim)
            if reason is None:
                supported_claims.append(payload)
            else:
                payload["reason"] = reason
                unsupported_claims.append(payload)

    verified_quotes: list[dict[str, Any]] = []
    unverified_quotes: list[dict[str, Any]] = []

    for quote in knowledge.quotes:
        quoted = _norm(quote.text)
        payload = _quote_payload(quote)

        if quoted and quoted in transcript_norm:
            verified_quotes.append(payload)
        else:
            payload["reason"] = "quotation does not exactly match transcript text"
            unverified_quotes.append(payload)

    contradictions: list[dict[str, Any]] = []

    for index, left in enumerate(all_claims):
        for right in all_claims[index + 1 :]:
            if claims_conflict(left, right):
                contradictions.append(
                    {
                        "claim_a": _claim_payload(left),
                        "claim_b": _claim_payload(right),
                        "reason": "similar claims contain conflicting numerical values",
                    }
                )

    report = {
        "summary": {
            "claims_total": len(all_claims),
            "claims_supported": len(supported_claims),
            "claims_unsupported": len(unsupported_claims),
            "quotes_total": len(knowledge.quotes),
            "quotes_verified": len(verified_quotes),
            "quotes_unverified": len(unverified_quotes),
            "potential_contradictions": len(contradictions),
            "transcript_terms": len(transcript_tokens),
            "strict_claims": strict_claims,
        },
        "supported_claims": supported_claims,
        "unsupported_claims": unsupported_claims,
        "potential_contradictions": contradictions,
        "verified_quotes": verified_quotes,
        "unverified_quotes": unverified_quotes,
    }

    return report


def filter_verified_quotes(
    knowledge: ConsolidatedKnowledge,
    report: dict[str, Any],
) -> ConsolidatedKnowledge:
    verified_keys = {
        normalize_whitespace(item["text"])
        for item in report.get("verified_quotes", [])
    }

    filtered = knowledge.model_copy(deep=True)
    filtered.quotes = [
        quote
        for quote in filtered.quotes
        if normalize_whitespace(quote.text) in verified_keys
    ]
    return filtered


TIMESTAMP_MARKER_RE = re.compile(r"\[\s*\d+(?:\.\d+)?\s*-->\s*\d+(?:\.\d+)?\s*\]")
QUOTED_SEGMENT_RE = re.compile(r'["“](.+?)["”]')
QUOTE_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*$")


def _extract_quote_candidates(line: str) -> list[str]:
    stripped = line.strip()
    if not stripped:
        return []

    quoted = [item.strip() for item in QUOTED_SEGMENT_RE.findall(stripped) if item.strip()]
    if quoted:
        return quoted

    if stripped.startswith(">"):
        candidate = stripped.lstrip("> ").strip()
    else:
        candidate = re.sub(r"^(?:[-*+]|\d+[.)])\s+", "", stripped).strip()

    candidate = re.split(r"\s+[-–—]\s+", candidate, maxsplit=1)[0].strip()
    candidate = candidate.strip("*_ ")
    return [candidate] if candidate else []


def sanitize_markdown_quotes(
    markdown: str,
    transcript: str,
) -> tuple[str, dict[str, Any]]:
    transcript_norm = _norm(transcript)
    lines = markdown.splitlines()
    output: list[str] = []
    verified: list[str] = []
    removed: list[str] = []
    index = 0

    while index < len(lines):
        line = lines[index]
        heading = QUOTE_HEADING_RE.match(line)

        if (
            heading
            and len(heading.group(1)) == 2
            and heading.group(2).strip().lower() in {"important quotes", "quotes"}
        ):
            section_lines: list[str] = []
            cursor = index + 1

            while cursor < len(lines):
                next_heading = QUOTE_HEADING_RE.match(lines[cursor])
                if next_heading and len(next_heading.group(1)) <= 2:
                    break
                section_lines.append(lines[cursor])
                cursor += 1

            kept_lines: list[str] = []
            for section_line in section_lines:
                if not section_line.strip():
                    continue
                candidates = _extract_quote_candidates(section_line)
                if candidates and all(
                    _norm(candidate) in transcript_norm for candidate in candidates
                ):
                    kept_lines.append(section_line.rstrip())
                    verified.extend(candidates)
                else:
                    removed.append(section_line.strip())

            if kept_lines:
                output.append(line)
                output.append("")
                output.extend(kept_lines)
                output.append("")
            else:
                while output and not output[-1].strip():
                    output.pop()

            index = cursor
            continue

        output.append(line)
        index += 1

    cleaned = "\n".join(output).strip() + "\n"
    return cleaned, {
        "verified_quotes": verified,
        "removed_quotes": removed,
        "removed_count": len(removed),
    }
