from __future__ import annotations

import logging
import math
import os
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Callable
from urllib.parse import urlsplit, urlunsplit

from semantic import cosine_similarity
from schemas import (
    ChunkExtraction,
    Claim,
    ConsolidatedKnowledge,
    Quote,
    Resource,
    Topic,
)


logger = logging.getLogger(__name__)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "for", "from", "had", "has", "have",
    "he", "her", "his", "i", "if", "in", "into", "is", "it", "its", "may",
    "might", "more", "most", "of", "on", "or", "our", "she", "should", "so",
    "some", "such", "than", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "those", "to", "was", "we", "were", "what",
    "when", "where", "which", "while", "who", "will", "with", "would", "you",
    "your",
}

HONORIFICS = {"dr", "prof", "professor", "mr", "mrs", "ms", "sir", "miss"}


def normalize_whitespace(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).split()).strip()


def normalize_key(value: Any) -> str:
    text = normalize_whitespace(value).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def _stem(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 5 and word.endswith("ing"):
        return word[:-3]
    if len(word) > 4 and word.endswith("ed"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def content_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", normalize_whitespace(text).lower())
    return {
        _stem(word)
        for word in words
        if word not in STOPWORDS and (len(word) > 1 or word.isdigit())
    }


def numeric_values(text: str) -> set[str]:
    matches = re.findall(r"\d[\d,]*(?:\.\d+)?", normalize_whitespace(text))
    values: set[str] = set()

    for raw in matches:
        normalized = raw.replace(",", "")

        if "." in normalized:
            normalized = normalized.rstrip("0").rstrip(".")
        normalized = normalized.lstrip("0") or "0"
        values.add(normalized)

    return values


def jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


MEASUREMENT_RE = re.compile(
    r"(\d[\d,]*(?:\.\d+)?)\s*(%|percent|hours?|hrs?|minutes?|mins?|seconds?|secs?|days?|weeks?|months?|years?|kg|mg|grams?|g|km|cm|mm|m|miles?|dollars?|usd|\$|words?|pages?)",
    re.IGNORECASE,
)
UNIT_MAP = {
    "percent": "%", "%": "%", "hour": "hour", "hours": "hour", "hr": "hour", "hrs": "hour",
    "minute": "minute", "minutes": "minute", "min": "minute", "mins": "minute",
    "second": "second", "seconds": "second", "sec": "second", "secs": "second",
    "day": "day", "days": "day", "week": "week", "weeks": "week",
    "month": "month", "months": "month", "year": "year", "years": "year",
    "kg": "kg", "mg": "mg", "gram": "g", "grams": "g", "g": "g",
    "km": "km", "cm": "cm", "mm": "mm", "m": "m", "mile": "mile", "miles": "mile",
    "dollar": "usd", "dollars": "usd", "usd": "usd", "$": "usd",
    "word": "word", "words": "word", "page": "page", "pages": "page",
}
MONTH_RE = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b(?:\s+\d{1,2})?(?:,?\s+(?:19|20)\d{2})?",
    re.IGNORECASE,
)
YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
NEGATION_RE = re.compile(
    r"\b(?:not|no|never|without|cannot|can't|won't|don't|doesn't|didn't|isn't|aren't|wasn't|weren't|shouldn't|couldn't|hardly|neither|nor)\b",
    re.IGNORECASE,
)
QUALIFIER_PHRASES = {
    "lower": ["at least", "no less than", "more than", "minimum", "at minimum", "greater than", "over", "above"],
    "upper": ["at most", "no more than", "less than", "maximum", "at maximum", "fewer than", "under", "below", "up to"],
}
DIRECTION_PAIRS = [
    (["increase", "increases", "increased", "improve", "improves", "improved", "raise", "raises", "boost", "boosts", "gain", "gains"], ["decrease", "decreases", "decreased", "reduce", "reduces", "reduced", "lower", "lowers", "worsen", "worsens", "hurt", "hurts", "lose", "loses"]),
    (["start", "use", "practice", "adopt", "allow", "include", "do"], ["stop", "avoid", "quit", "prevent", "ban", "exclude", "never"]),
    (["before", "earlier", "first", "prior"], ["after", "later", "last", "following"]),
]
ENTITY_STOPWORDS = {
    "the", "this", "that", "these", "those", "a", "an", "it", "they", "we",
    "you", "i", "in", "on", "at", "for", "and", "but", "or", "if", "when",
    "while", "after", "before", "however", "yet", "also", "research", "studies",
    "speaker", "people", "person", "imagine", "for", "from", "as", "by", "to",
}


def extract_measurements(text: str) -> set[tuple[str, str]]:
    results: set[tuple[str, str]] = set()
    for number, unit in MEASUREMENT_RE.findall(normalize_whitespace(text)):
        normalized = number.replace(",", "")
        if "." in normalized:
            normalized = normalized.rstrip("0").rstrip(".")
        normalized = normalized.lstrip("0") or "0"
        results.add((normalized, UNIT_MAP.get(unit.lower(), unit.lower())))
    return results


def extract_dates(text: str) -> set[str]:
    dates: set[str] = set()
    for match in MONTH_RE.findall(normalize_whitespace(text)):
        dates.add(" ".join(match.lower().replace(",", " ").split()))
    for year in YEAR_RE.findall(normalize_whitespace(text)):
        dates.add(year)
    return dates


def _strip_qualifiers(text: str) -> tuple[str, set[str]]:
    lowered = normalize_whitespace(text).lower()
    lowered = re.sub(r"\bnot only\b", " ", lowered)
    found: set[str] = set()
    pairs = [
        (phrase, bound)
        for bound, phrases in QUALIFIER_PHRASES.items()
        for phrase in phrases
    ]
    for phrase, bound in sorted(pairs, key=lambda item: len(item[0]), reverse=True):
        pattern = r"\b" + re.escape(phrase) + r"\b"
        if re.search(pattern, lowered):
            found.add(bound)
            lowered = re.sub(pattern, " ", lowered)
    return lowered, found


def _has_negation(text: str) -> bool:
    cleaned, _ = _strip_qualifiers(text)
    return bool(NEGATION_RE.search(cleaned))


def _qualifier_sets(text: str) -> set[str]:
    _, found = _strip_qualifiers(text)
    return found


def _direction_sides(text: str) -> set[int]:
    lowered = normalize_whitespace(text).lower()
    sides: set[int] = set()
    for index, (left, right) in enumerate(DIRECTION_PAIRS):
        if any(re.search(r"\b" + re.escape(word) + r"\b", lowered) for word in left):
            sides.add(index + 1)
        if any(re.search(r"\b" + re.escape(word) + r"\b", lowered) for word in right):
            sides.add(-(index + 1))
    return sides


def _entity_set(text: str) -> set[str]:
    cleaned = normalize_whitespace(text)
    entities: set[str] = set()
    previous_token = ""

    for match in re.finditer(r"\b[A-Z][A-Za-z0-9'-]*\b", cleaned):
        token = match.group(0)
        sentence_start = match.start() == 0

        if not sentence_start:
            prefix = cleaned[: match.start()].rstrip()
            if prefix and prefix[-1] in ".!?":
                if previous_token.lower().rstrip(".") not in HONORIFICS:
                    sentence_start = True

        if not sentence_start:
            lower = token.lower().strip("'-")
            if lower and lower not in ENTITY_STOPWORDS and lower not in HONORIFICS:
                entities.add(token)

        previous_token = token

    return entities


def claim_conflict_reasons(left: Claim, right: Claim) -> list[str]:
    left_text = left.text
    right_text = right.text
    reasons: list[str] = []

    left_numbers = numeric_values(left_text)
    right_numbers = numeric_values(right_text)
    if left_numbers != right_numbers:
        reasons.append("different numerical values")

    left_measurements = extract_measurements(left_text)
    right_measurements = extract_measurements(right_text)
    if left_measurements != right_measurements and (
        left_measurements or right_measurements
    ):
        reasons.append("different numerical units or measurements")

    left_dates = extract_dates(left_text)
    right_dates = extract_dates(right_text)
    if left_dates and right_dates and left_dates != right_dates:
        reasons.append("different dates")

    if _has_negation(left_text) != _has_negation(right_text):
        reasons.append("negation difference")

    left_qualifiers = _qualifier_sets(left_text)
    right_qualifiers = _qualifier_sets(right_text)
    if left_qualifiers != right_qualifiers and (left_qualifiers or right_qualifiers):
        reasons.append("different conditions or qualifiers")

    left_sides = _direction_sides(left_text)
    right_sides = _direction_sides(right_text)
    if any(-side in right_sides for side in left_sides):
        reasons.append("opposite direction or recommendation")

    left_entities = _entity_set(left_text)
    right_entities = _entity_set(right_text)
    if left_entities and right_entities and left_entities != right_entities:
        if not (left_entities <= right_entities or right_entities <= left_entities):
            reasons.append("different named entities")

    return reasons


def claims_similar(left: Claim, right: Claim) -> float:
    left_key = normalize_key(left.text)
    right_key = normalize_key(right.text)

    if left_key and left_key == right_key:
        return 1.0

    left_tokens = content_tokens(left.text)
    right_tokens = content_tokens(right.text)
    token_score = jaccard(left_tokens, right_tokens)
    sequence_score = SequenceMatcher(None, left_key, right_key).ratio()

    return max(token_score, sequence_score)


def claims_conflict(left: Claim, right: Claim) -> bool:
    if claims_similar(left, right) < 0.55:
        return False
    return bool(claim_conflict_reasons(left, right))


def should_merge_claims(left: Claim, right: Claim) -> bool:
    left_key = normalize_key(left.text)
    right_key = normalize_key(right.text)

    if not left_key or not right_key:
        return False

    if left_key == right_key:
        return True

    if claims_similar(left, right) < 0.85:
        return False

    return not claim_conflict_reasons(left, right)


def _merge_claim(target: Claim, incoming: Claim) -> None:
    existing_evidence = [target.evidence] + list(target.additional_evidence)

    for evidence in [incoming.evidence] + list(incoming.additional_evidence):
        evidence = normalize_whitespace(evidence)
        if evidence and evidence not in existing_evidence:
            if not target.evidence:
                target.evidence = evidence
            else:
                target.additional_evidence.append(evidence)
            existing_evidence.append(evidence)

    for chunk_id in [incoming.chunk_id] + list(incoming.source_chunk_ids):
        if chunk_id is not None and chunk_id not in target.source_chunk_ids:
            target.source_chunk_ids.append(chunk_id)

    if target.chunk_id is None and incoming.chunk_id is not None:
        target.chunk_id = incoming.chunk_id

    if target.timestamp is None:
        target.timestamp = incoming.timestamp
    elif incoming.timestamp is not None and incoming.timestamp != target.timestamp:
        if incoming.timestamp not in target.source_timestamps:
            target.source_timestamps.append(incoming.timestamp)

    for timestamp in incoming.source_timestamps:
        if timestamp not in target.source_timestamps and timestamp != target.timestamp:
            target.source_timestamps.append(timestamp)

    target.source_timestamps = sorted(set(target.source_timestamps))


def _merge_text(first: str, second: str) -> str:
    first = normalize_whitespace(first)
    second = normalize_whitespace(second)

    if not first:
        return second
    if not second:
        return first

    first_key = normalize_key(first)
    second_key = normalize_key(second)

    if first_key == second_key:
        return first if len(first) >= len(second) else second

    if second_key and second_key in first_key:
        return first
    if first_key and first_key in second_key:
        return second

    return f"{first.rstrip()} {second.lstrip()}"


def _topic_similarity(first: str, second: str) -> float:
    first_key = normalize_key(first)
    second_key = normalize_key(second)

    if first_key and first_key == second_key:
        return 1.0

    first_tokens = content_tokens(first)
    second_tokens = content_tokens(second)

    return jaccard(first_tokens, second_tokens)


def _append_unique(items: list[str], value: str) -> bool:
    value = normalize_whitespace(value)
    if not value:
        return False

    key = normalize_key(value)
    if any(normalize_key(existing) == key for existing in items):
        return False

    items.append(value)
    return True


@dataclass
class _DedupContext:
    embeddings: dict[str, list[float]] = field(default_factory=dict)
    verifier: Callable[[str, str], Any] | None = None
    high_threshold: float = 0.92
    review_threshold: float = 0.80
    decisions: list[dict[str, Any]] | None = None


def _normalize_relation(value: Any) -> str:
    if isinstance(value, dict):
        value = value.get("relation") or value.get("label") or ""
    text = str(value or "").strip().lower()
    aliases = {
        "same": "equivalent",
        "duplicate": "equivalent",
        "equivalent": "equivalent",
        "complementary": "complementary",
        "contradictory": "contradictory",
        "contradiction": "contradictory",
        "unrelated": "unrelated",
        "different": "unrelated",
    }
    return aliases.get(text, text or "unrelated")


def _record_decision(
    ctx: _DedupContext,
    *,
    left: Claim,
    right: Claim,
    method: str,
    action: str,
    relation: str,
    similarity: float | None = None,
    reasons: list[str] | None = None,
) -> None:
    if ctx.decisions is None:
        return
    ctx.decisions.append(
        {
            "left_text": left.text,
            "right_text": right.text,
            "left_chunk_id": left.chunk_id,
            "right_chunk_id": right.chunk_id,
            "method": method,
            "action": action,
            "relation": relation,
            "similarity": round(similarity, 4) if similarity is not None else None,
            "conflict_reasons": list(reasons or []),
            "evidence_preserved": bool(left.evidence or right.evidence),
        }
    )


def _semantic_similarity(left: Claim, right: Claim, ctx: _DedupContext) -> float | None:
    if not ctx.embeddings:
        return None
    left_vec = ctx.embeddings.get(normalize_whitespace(left.text))
    right_vec = ctx.embeddings.get(normalize_whitespace(right.text))
    if not left_vec or not right_vec:
        return None
    try:
        return cosine_similarity(left_vec, right_vec)
    except Exception:
        return None


def _merge_topic(
    target: Topic,
    incoming: Topic,
    stats: dict[str, int],
    ctx: _DedupContext,
) -> None:
    target.explanation = _merge_text(target.explanation, incoming.explanation)

    for example in incoming.examples:
        _append_unique(target.examples, example)

    for method in getattr(incoming, "methods", []) or []:
        _append_unique(target.methods, method)

    for incoming_recommendation in incoming.recommendations:
        rec_copy = incoming_recommendation.model_copy(deep=True)
        rec_key = normalize_key(rec_copy.text)
        if not rec_key:
            continue
        matched = False
        for existing_rec in target.recommendations:
            if normalize_key(existing_rec.text) != rec_key:
                continue
            existing_type = normalize_key(existing_rec.recommendation_type) or "general"
            incoming_type = normalize_key(rec_copy.recommendation_type) or "general"
            if existing_type == incoming_type or "general" in {existing_type, incoming_type}:
                if existing_type == "general" and incoming_type != "general":
                    existing_rec.recommendation_type = rec_copy.recommendation_type
                if not existing_rec.context and rec_copy.context:
                    existing_rec.context = rec_copy.context
                if not existing_rec.evidence and rec_copy.evidence:
                    existing_rec.evidence = rec_copy.evidence
                if existing_rec.timestamp is None:
                    existing_rec.timestamp = rec_copy.timestamp
                for claim_id in rec_copy.source_claim_ids:
                    if claim_id not in existing_rec.source_claim_ids:
                        existing_rec.source_claim_ids.append(claim_id)
                matched = True
                break
        if not matched:
            target.recommendations.append(rec_copy)

    for limitation in getattr(incoming, "limitations", []) or []:
        _append_unique(target.limitations, limitation)

    for incoming_claim in incoming.claims:
        incoming_copy = incoming_claim.model_copy(deep=True)
        merged = False

        for existing in target.claims:
            lexical_score = claims_similar(existing, incoming_copy)
            if should_merge_claims(existing, incoming_copy):
                _merge_claim(existing, incoming_copy)
                existing.dedup_method = "lexical"
                stats["merged_duplicate_claims"] += 1
                stats["lexical_merged_claims"] = stats.get("lexical_merged_claims", 0) + 1
                _record_decision(
                    ctx,
                    left=existing,
                    right=incoming_copy,
                    method="lexical",
                    action="merge",
                    relation="equivalent",
                    similarity=lexical_score,
                )
                merged = True
                break

            similarity = _semantic_similarity(existing, incoming_copy, ctx)
            if similarity is None or similarity < ctx.review_threshold:
                continue

            stats["semantic_candidates"] = stats.get("semantic_candidates", 0) + 1
            reasons = claim_conflict_reasons(existing, incoming_copy)

            if reasons:
                stats["conflict_blocked_merges"] = (
                    stats.get("conflict_blocked_merges", 0) + 1
                )
                _record_decision(
                    ctx,
                    left=existing,
                    right=incoming_copy,
                    method="semantic",
                    action="separate",
                    relation="conflict",
                    similarity=similarity,
                    reasons=reasons,
                )
                continue

            if similarity >= ctx.high_threshold:
                _merge_claim(existing, incoming_copy)
                existing.dedup_method = "semantic"
                stats["merged_duplicate_claims"] += 1
                stats["semantic_merged_claims"] = (
                    stats.get("semantic_merged_claims", 0) + 1
                )
                _record_decision(
                    ctx,
                    left=existing,
                    right=incoming_copy,
                    method="semantic",
                    action="merge",
                    relation="equivalent",
                    similarity=similarity,
                )
                merged = True
                break

            if ctx.verifier is not None:
                try:
                    relation = _normalize_relation(
                        ctx.verifier(existing.text, incoming_copy.text)
                    )
                except Exception as exc:
                    logger.warning("Semantic verifier failed: %s", exc)
                    relation = "unrelated"

                if relation == "equivalent":
                    _merge_claim(existing, incoming_copy)
                    existing.dedup_method = "semantic+llm"
                    stats["merged_duplicate_claims"] += 1
                    stats["semantic_merged_claims"] = (
                        stats.get("semantic_merged_claims", 0) + 1
                    )
                    stats["llm_verified_merges"] = (
                        stats.get("llm_verified_merges", 0) + 1
                    )
                    _record_decision(
                        ctx,
                        left=existing,
                        right=incoming_copy,
                        method="semantic+llm",
                        action="merge",
                        relation=relation,
                        similarity=similarity,
                    )
                    merged = True
                    break

                if relation == "complementary":
                    stats["complementary_claims"] = (
                        stats.get("complementary_claims", 0) + 1
                    )
                    _record_decision(
                        ctx,
                        left=existing,
                        right=incoming_copy,
                        method="semantic+llm",
                        action="group",
                        relation=relation,
                        similarity=similarity,
                    )
                elif relation == "contradictory":
                    stats["conflict_blocked_merges"] = (
                        stats.get("conflict_blocked_merges", 0) + 1
                    )
                    _record_decision(
                        ctx,
                        left=existing,
                        right=incoming_copy,
                        method="semantic+llm",
                        action="separate",
                        relation=relation,
                        similarity=similarity,
                    )
                else:
                    _record_decision(
                        ctx,
                        left=existing,
                        right=incoming_copy,
                        method="semantic+llm",
                        action="separate",
                        relation=relation,
                        similarity=similarity,
                    )
            else:
                _record_decision(
                    ctx,
                    left=existing,
                    right=incoming_copy,
                    method="semantic",
                    action="separate",
                    relation="needs_review",
                    similarity=similarity,
                )

        if not merged:
            target.claims.append(incoming_copy)


def _entity_key(name: str) -> str:
    words = normalize_key(name).split()
    if words and words[0] in HONORIFICS:
        words = words[1:]
    return " ".join(words)


def merge_entities(names: list[str]) -> tuple[list[str], int]:
    by_key: dict[str, str] = {}
    order: list[str] = []
    total = 0

    for raw_name in names:
        name = normalize_whitespace(raw_name)
        if not name:
            continue
        total += 1

        key = _entity_key(name) or normalize_key(name)
        if not key:
            continue

        if key not in by_key:
            by_key[key] = name
            order.append(key)
        else:
            existing = by_key[key]
            if len(name) > len(existing) and key in _entity_key(name):
                by_key[key] = name

    merged = [by_key[key] for key in order]
    return merged, total - len(merged)


def _normalize_url(url: str) -> str:
    url = normalize_whitespace(url).rstrip(".,);]")

    try:
        parts = urlsplit(url)
        scheme = parts.scheme.lower()
        netloc = parts.netloc.lower()
        path = parts.path.rstrip("/") if parts.path not in ("", "/") else parts.path
        return urlunsplit((scheme, netloc, path, parts.query, parts.fragment))
    except Exception:
        return url


def _embedding_texts(
    matcher: Any,
    texts: list[str],
) -> dict[str, list[float]]:
    normalized_texts = list(dict.fromkeys(normalize_whitespace(t) for t in texts if normalize_whitespace(t)))
    if not normalized_texts:
        return {}
    if hasattr(matcher, "encode_batch"):
        vectors = matcher.encode_batch(normalized_texts)
    elif callable(matcher):
        vectors = matcher(normalized_texts)
    else:
        raise TypeError("semantic_matcher must expose encode_batch(texts) or be callable")
    if len(vectors) != len(normalized_texts):
        raise ValueError("semantic_matcher returned the wrong number of embeddings")
    return {
        text: [float(x) for x in vector]
        for text, vector in zip(normalized_texts, vectors)
    }


def consolidate_extractions(
    extractions: list[ChunkExtraction],
    *,
    semantic_matcher: Any = None,
    llm_verifier: Callable[[str, str], Any] | None = None,
    semantic_high_threshold: float | None = None,
    semantic_review_threshold: float | None = None,
    decisions: list[dict[str, Any]] | None = None,
) -> tuple[ConsolidatedKnowledge, dict[str, int]]:
    high_threshold = float(
        semantic_high_threshold
        if semantic_high_threshold is not None
        else os.getenv("SEMANTIC_HIGH_THRESHOLD", "0.92")
    )
    review_threshold = float(
        semantic_review_threshold
        if semantic_review_threshold is not None
        else os.getenv("SEMANTIC_REVIEW_THRESHOLD", "0.80")
    )
    if high_threshold < review_threshold:
        raise ValueError(
            "SEMANTIC_HIGH_THRESHOLD must be >= SEMANTIC_REVIEW_THRESHOLD."
        )

    stats = {
        "merged_duplicate_claims": 0,
        "merged_duplicate_topics": 0,
        "merged_duplicate_quotes": 0,
        "merged_duplicate_people": 0,
        "merged_duplicate_resources": 0,
        "merged_duplicate_urls": 0,
        "lexical_merged_claims": 0,
        "semantic_merged_claims": 0,
        "llm_verified_merges": 0,
        "semantic_candidates": 0,
        "complementary_claims": 0,
        "conflict_blocked_merges": 0,
        "semantic_embedding_errors": 0,
    }

    embeddings: dict[str, list[float]] = {}
    if semantic_matcher is not None:
        all_claim_texts = [
            claim.text
            for extraction in extractions
            for topic in extraction.topics
            for claim in topic.claims
        ]
        try:
            embeddings = _embedding_texts(semantic_matcher, all_claim_texts)
        except Exception as exc:
            logger.warning(
                "Semantic embeddings unavailable (%s); falling back to lexical deduplication.",
                exc,
            )
            stats["semantic_embedding_errors"] += 1
            embeddings = {}
            semantic_matcher = None

    ctx = _DedupContext(
        embeddings=embeddings,
        verifier=llm_verifier,
        high_threshold=high_threshold,
        review_threshold=review_threshold,
        decisions=decisions,
    )

    topics: list[Topic] = []
    quotes: list[Quote] = []
    people_all: list[str] = []
    resources: list[Resource] = []
    urls_all: list[str] = []

    total_claims = 0

    for extraction in extractions:
        for topic in extraction.topics:
            total_claims += len(topic.claims)
            for incoming_claim in topic.claims:
                if incoming_claim.chunk_id is None:
                    incoming_claim.chunk_id = extraction.chunk_id
                if extraction.chunk_id not in incoming_claim.source_chunk_ids:
                    incoming_claim.source_chunk_ids.append(extraction.chunk_id)

            incoming_topic = topic.model_copy(deep=True)

            for existing in topics:
                if _topic_similarity(existing.name, incoming_topic.name) >= 0.65:
                    _merge_topic(existing, incoming_topic, stats, ctx)
                    stats["merged_duplicate_topics"] += 1
                    break
            else:
                incoming_topic.claims = []
                for incoming_claim in topic.claims:
                    claim_copy = incoming_claim.model_copy(deep=True)
                    if claim_copy.chunk_id is None:
                        claim_copy.chunk_id = extraction.chunk_id
                    if extraction.chunk_id not in claim_copy.source_chunk_ids:
                        claim_copy.source_chunk_ids.append(extraction.chunk_id)
                    incoming_topic.claims.append(claim_copy)
                topics.append(incoming_topic)

        for quote in extraction.quotes:
            quote_key = normalize_key(quote.text)
            if not quote_key:
                continue

            for existing in quotes:
                if normalize_key(existing.text) == quote_key:
                    for chunk_id in [quote.chunk_id] + list(quote.source_chunk_ids):
                        if chunk_id is not None and chunk_id not in existing.source_chunk_ids:
                            existing.source_chunk_ids.append(chunk_id)
                    if existing.timestamp is None:
                        existing.timestamp = quote.timestamp
                    if not existing.speaker and quote.speaker:
                        existing.speaker = quote.speaker
                    stats["merged_duplicate_quotes"] += 1
                    break
            else:
                quotes.append(quote.model_copy(deep=True))

        people_all.extend(extraction.people)

        for resource in extraction.resources:
            key = (normalize_key(resource.name), normalize_key(resource.type))
            for existing in resources:
                existing_key = (
                    normalize_key(existing.name),
                    normalize_key(existing.type),
                )
                if existing_key == key:
                    existing.context = _merge_text(existing.context, resource.context)
                    for chunk_id in [resource.chunk_id] + list(resource.source_chunk_ids):
                        if chunk_id is not None and chunk_id not in existing.source_chunk_ids:
                            existing.source_chunk_ids.append(chunk_id)
                    stats["merged_duplicate_resources"] += 1
                    break
            else:
                resources.append(resource.model_copy(deep=True))

        for url in extraction.urls:
            normalized_url = _normalize_url(url)
            if not normalized_url:
                continue
            key = normalize_key(normalized_url)
            if any(normalize_key(_normalize_url(existing)) == key for existing in urls_all):
                stats["merged_duplicate_urls"] += 1
            else:
                urls_all.append(normalized_url)

    people, merged_people = merge_entities(people_all)
    stats["merged_duplicate_people"] = merged_people

    consolidated = ConsolidatedKnowledge(
        topics=topics,
        quotes=quotes,
        people=people,
        resources=resources,
        urls=urls_all,
    )

    claim_counter = 1
    for topic in topics:
        for claim in topic.claims:
            claim.claim_id = f"claim_{claim_counter:03d}"
            claim_counter += 1
            claim.numerical_values = sorted(numeric_values(claim.text))
            claim.entities = sorted(
                {
                    match.group(0).strip()
                    for match in re.finditer(
                        r"\b[A-Z][A-Za-z0-9]*(?:\s+[A-Z][A-Za-z0-9]*)*\b",
                        claim.text,
                    )
                }
            )

    consolidated_claims = sum(len(topic.claims) for topic in topics)
    stats["extracted_claims"] = total_claims
    stats["consolidated_claims"] = consolidated_claims

    return consolidated, stats


def consolidate_topics(topics: list[Topic]) -> tuple[list[Topic], dict[str, int]]:
    extraction = ChunkExtraction(chunk_id=1, topics=topics)
    knowledge, stats = consolidate_extractions([extraction])
    return knowledge.topics, stats
