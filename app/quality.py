from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any

from consolidation import content_tokens, normalize_whitespace, numeric_values
from schemas import ConsolidatedKnowledge, FinalDocument, PersonResource


ALLOWED_ENTITY_TYPES = {
    "person",
    "organization",
    "channel",
    "tool",
    "book",
    "paper",
    "website",
    "resource",
}

ENTITY_TYPE_ALIASES = {
    "people": "person",
    "speaker": "person",
    "author": "person",
    "researcher": "person",
    "company": "organization",
    "institution": "organization",
    "group": "organization",
    "org": "organization",
    "software": "tool",
    "app": "tool",
    "library": "tool",
    "framework": "tool",
    "article": "paper",
    "research paper": "paper",
    "study": "paper",
    "publication": "paper",
    "site": "website",
    "url": "website",
    "webpage": "website",
}

HONORIFIC_WORDS = {
    "dr", "prof", "professor", "mr", "mrs", "ms", "sir", "miss",
}

STRONG_CLAIM_TERMS_RE = re.compile(
    r"\b(?:cures?|cured|curing|proves?|proved|proven|guarantees?|guaranteed|"
    r"eliminates?|eliminated|definitively|always|never|completely|permanently|"
    r"reverses?|reversed|treats?|treated|prevents?|prevented)\b",
    re.IGNORECASE,
)

GENERIC_SPEAKERS = {"speaker", "unknown", "n/a", "na", "narrator", "none"}

SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
SECTION_ORDER = [
    "Executive Summary",
    "Key Insights",
    "Detailed Notes",
    "Final Takeaways",
]


def split_sentences(text: str) -> list[str]:
    text = normalize_whitespace(text)
    if not text:
        return []
    return [part.strip() for part in SENTENCE_RE.split(text) if part.strip()]


def normalize_sentence(text: str) -> str:
    text = normalize_whitespace(text).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def _similarity(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    return SequenceMatcher(None, left, right).ratio()


def analyze_document_repetition(document: FinalDocument) -> dict[str, Any]:
    sections: dict[str, list[str]] = {
        "Executive Summary": split_sentences(document.executive_summary),
        "Key Insights": [],
        "Detailed Notes": [],
        "Final Takeaways": [],
    }

    for insight in document.key_insights:
        sections["Key Insights"].extend(split_sentences(insight.explanation))

    for note in document.detailed_notes:
        sections["Detailed Notes"].extend(split_sentences(note.content))

    for item in document.final_takeaways:
        sections["Final Takeaways"].extend(split_sentences(item))

    return _analyze_section_sentences(sections)


def analyze_markdown_repetition(markdown: str) -> dict[str, Any]:
    sections: dict[str, list[str]] = {name: [] for name in SECTION_ORDER}
    current_section: str | None = None

    for line in (markdown or "").splitlines():
        if line.startswith("## "):
            title = line[3:].strip().lower()
            current_section = {
                "executive summary": "Executive Summary",
                "key insights": "Key Insights",
                "detailed notes": "Detailed Notes",
                "final takeaways": "Final Takeaways",
            }.get(title)
            continue

        if current_section and line.strip() and not line.lstrip().startswith("#"):
            sections[current_section].extend(split_sentences(line))

    return _analyze_section_sentences(sections)


def _analyze_section_sentences(
    sections: dict[str, list[str]],
) -> dict[str, Any]:
    seen: dict[str, tuple[str, str]] = {}
    repeated_exact: list[dict[str, Any]] = []
    near_duplicates: list[dict[str, Any]] = []
    all_previous: list[tuple[str, str, str]] = []

    for section_name in SECTION_ORDER:
        for sentence in sections.get(section_name, []):
            normalized = normalize_sentence(sentence)
            if len(normalized) < 25 or len(normalized.split()) < 5:
                continue

            if normalized in seen:
                first_section, first_sentence = seen[normalized]
                if first_section != section_name:
                    repeated_exact.append(
                        {
                            "sentence": sentence,
                            "first_sentence": first_sentence,
                            "first_section": first_section,
                            "later_section": section_name,
                        }
                    )
            else:
                seen[normalized] = (section_name, sentence)

            for previous_section, previous_sentence, previous_norm in all_previous:
                if previous_section == section_name or previous_norm == normalized:
                    continue
                score = _similarity(normalized, previous_norm)
                if score >= 0.90:
                    near_duplicates.append(
                        {
                            "sentence": sentence,
                            "similar_sentence": previous_sentence,
                            "first_section": previous_section,
                            "later_section": section_name,
                            "similarity": round(score, 4),
                        }
                    )
                    break

            all_previous.append((section_name, sentence, normalized))

    return {
        "repeated_exact": repeated_exact,
        "near_duplicates": near_duplicates,
        "repeated_content_count": len(repeated_exact) + len(near_duplicates),
        "exact_count": len(repeated_exact),
        "near_count": len(near_duplicates),
    }


def deduplicate_document_repetition(
    document: FinalDocument,
) -> tuple[FinalDocument, dict[str, Any]]:
    document_copy = document.model_copy(deep=True)
    seen: dict[str, tuple[str, str]] = {}
    removed: list[dict[str, Any]] = []

    def clean_sentences(
        text: str,
        section_name: str,
        *,
        allow_empty: bool = True,
    ) -> str:
        kept: list[str] = []
        for sentence in split_sentences(text):
            normalized = normalize_sentence(sentence)
            if normalized in seen:
                first_section, first_sentence = seen[normalized]
                removed.append(
                    {
                        "sentence": sentence,
                        "removed_from": section_name,
                        "kept_in": first_section,
                        "kept_sentence": first_sentence,
                    }
                )
                continue
            if normalized:
                seen[normalized] = (section_name, sentence)
            kept.append(sentence)
        return " ".join(kept).strip() if allow_empty else text.strip()

    document_copy.executive_summary = clean_sentences(
        document_copy.executive_summary,
        "Executive Summary",
    )

    cleaned_insights = []
    for insight in document_copy.key_insights:
        original = insight.explanation
        insight.explanation = clean_sentences(original, "Key Insights")
        if insight.explanation.strip() or insight.title.strip():
            if not insight.explanation.strip() and original.strip():
                continue
            cleaned_insights.append(insight)
    document_copy.key_insights = cleaned_insights

    cleaned_notes = []
    for note in document_copy.detailed_notes:
        original = note.content
        note.content = clean_sentences(original, "Detailed Notes")
        if note.content.strip():
            cleaned_notes.append(note)
        elif not original.strip():
            continue
    document_copy.detailed_notes = cleaned_notes

    cleaned_takeaways = []
    for item in document_copy.final_takeaways:
        cleaned = clean_sentences(item, "Final Takeaways")
        if cleaned.strip():
            cleaned_takeaways.append(cleaned)
    document_copy.final_takeaways = cleaned_takeaways

    report = {
        "removed_exact": removed,
        "removed_count": len(removed),
        "repetition": analyze_document_repetition(document_copy),
    }
    return document_copy, report


def _name_key(name: str) -> str:
    words = re.findall(r"[a-z0-9]+", str(name or "").lower())
    if words and words[0] in HONORIFIC_WORDS:
        words = words[1:]
    return " ".join(words)


def _transcript_mentions(name: str, transcript_norm: str) -> bool:
    key = _name_key(name)
    if not key:
        return False
    if key in transcript_norm:
        return True
    full = " ".join(re.findall(r"[a-z0-9]+", str(name or "").lower()))
    return bool(full and full in transcript_norm)


def _normalize_entity_type(raw_type: str) -> tuple[str, bool]:
    lower = normalize_whitespace(raw_type).lower()
    mapped = ENTITY_TYPE_ALIASES.get(lower, lower)
    if mapped in ALLOWED_ENTITY_TYPES:
        return mapped, mapped != lower
    return "resource", True


def sanitize_document_entities(
    document: FinalDocument,
    knowledge: ConsolidatedKnowledge,
    metadata: dict[str, Any] | None,
    transcript: str,
) -> tuple[FinalDocument, dict[str, Any]]:
    document_copy = document.model_copy(deep=True)
    transcript_norm = " ".join(re.findall(r"[a-z0-9]+", (transcript or "").lower()))
    metadata = metadata or {}

    allowed_people: dict[str, str] = {}
    for person in knowledge.people:
        key = _name_key(person)
        if key:
            allowed_people[key] = normalize_whitespace(person)

    allowed_resources: dict[str, Any] = {}
    for resource in knowledge.resources:
        key = _name_key(resource.name)
        if key:
            allowed_resources[key] = resource

    metadata_values = {
        key: _name_key(str(metadata.get(key, "")))
        for key in ("uploader", "channel", "title", "source_url")
        if metadata.get(key)
    }
    uploader_channel_keys = {
        value
        for value in (
            _name_key(str(metadata.get("uploader", ""))),
            _name_key(str(metadata.get("channel", ""))),
        )
        if value
    }
    metadata_all_keys = {value for value in metadata_values.values() if value}

    removed: list[dict[str, Any]] = []
    reclassified: list[dict[str, Any]] = []
    kept: list[PersonResource] = []
    seen: dict[tuple[str, str], PersonResource] = {}

    for entry in document_copy.people_and_resources:
        name = normalize_whitespace(entry.name)
        if not name:
            continue

        key = _name_key(name)
        original_type = normalize_whitespace(entry.type).lower() or "resource"
        normalized_type, changed = _normalize_entity_type(original_type)

        if key in allowed_resources:
            resource = allowed_resources[key]
            new_type, type_changed = _normalize_entity_type(resource.type)
            entry.name = normalize_whitespace(resource.name)
            entry.type = new_type
            if not entry.context:
                entry.context = normalize_whitespace(resource.context)
            if new_type != original_type or type_changed or entry.name != name:
                reclassified.append(
                    {
                        "name": entry.name,
                        "from_type": original_type,
                        "to_type": new_type,
                        "reason": "normalized using transcript resource evidence",
                    }
                )
        elif key in allowed_people:
            entry.name = allowed_people[key]
            entry.type = "person"
            if original_type != "person":
                reclassified.append(
                    {
                        "name": entry.name,
                        "from_type": original_type,
                        "to_type": "person",
                        "reason": "identified as a person in transcript extraction",
                    }
                )
        else:
            if key in uploader_channel_keys or (
                key in metadata_all_keys and key in uploader_channel_keys
            ):
                removed.append(
                    {
                        "name": name,
                        "type": normalized_type,
                        "reason": "matches uploader/channel metadata and is not independently identified in the transcript",
                    }
                )
                continue

            if not _transcript_mentions(name, transcript_norm):
                removed.append(
                    {
                        "name": name,
                        "type": normalized_type,
                        "reason": "not explicitly mentioned in transcript",
                    }
                )
                continue

            entry.type = normalized_type
            if changed:
                reclassified.append(
                    {
                        "name": name,
                        "from_type": original_type,
                        "to_type": normalized_type,
                        "reason": "invalid or alias entity category normalized",
                    }
                )

        dedupe_key = (_name_key(entry.name), entry.type)
        if dedupe_key in seen:
            existing = seen[dedupe_key]
            if entry.context and entry.context not in existing.context:
                existing.context = (
                    f"{existing.context} {entry.context}".strip()
                    if existing.context
                    else entry.context
                )
            removed.append(
                {
                    "name": entry.name,
                    "type": entry.type,
                    "reason": "duplicate entity entry merged",
                }
            )
            continue

        seen[dedupe_key] = entry
        kept.append(entry)

    document_copy.people_and_resources = kept
    report = {
        "removed": removed,
        "reclassified": reclassified,
        "removed_count": len(removed),
        "reclassified_count": len(reclassified),
        "remaining_count": len(kept),
    }
    return document_copy, report


def sanitize_document_quotes(
    document: FinalDocument,
    knowledge: ConsolidatedKnowledge,
    metadata: dict[str, Any] | None,
    transcript: str,
) -> tuple[FinalDocument, dict[str, Any]]:
    document_copy = document.model_copy(deep=True)
    transcript_norm = " ".join(re.findall(r"[a-z0-9]+", (transcript or "").lower()))
    metadata = metadata or {}

    allowed_people = {
        _name_key(person): normalize_whitespace(person)
        for person in knowledge.people
        if _name_key(person) and _transcript_mentions(person, transcript_norm)
    }
    uploader_channel_keys = {
        key
        for key in (
            _name_key(str(metadata.get("uploader", ""))),
            _name_key(str(metadata.get("channel", ""))),
        )
        if key
    }

    changes: list[dict[str, Any]] = []
    changed_count = 0

    for quote in document_copy.important_quotes:
        original = normalize_whitespace(quote.speaker)
        if not original:
            quote.speaker = None
            continue

        original_key = _name_key(original)
        if original_key in GENERIC_SPEAKERS:
            quote.speaker = None
            changes.append(
                {
                    "quote": quote.text,
                    "previous_speaker": original,
                    "new_speaker": None,
                    "reason": "generic placeholder speaker replaced with timestamp attribution",
                }
            )
            changed_count += 1
            continue

        if original_key in allowed_people and _transcript_mentions(original, transcript_norm):
            quote.speaker = allowed_people[original_key]
            continue

        if original_key in uploader_channel_keys:
            reason = "uploader/channel metadata is not a supported speaker attribution"
        else:
            reason = "speaker attribution is not supported by transcript evidence"

        quote.speaker = None
        changes.append(
            {
                "quote": quote.text,
                "previous_speaker": original,
                "new_speaker": None,
                "reason": reason,
            }
        )
        changed_count += 1

    report = {
        "changes": changes,
        "changed_count": changed_count,
        "remaining_named_count": sum(1 for q in document_copy.important_quotes if q.speaker),
    }
    return document_copy, report


def detect_overstatement(text: str, evidence: str) -> list[str]:
    text_terms = {
        match.group(0).lower()
        for match in STRONG_CLAIM_TERMS_RE.finditer(text or "")
    }
    if not text_terms:
        return []

    evidence_lower = normalize_whitespace(evidence).lower()
    return sorted(
        term for term in text_terms
        if not re.search(r"\b" + re.escape(term) + r"\b", evidence_lower)
    )


def sanitize_document_scientific_claims(
    document: FinalDocument,
    knowledge: ConsolidatedKnowledge,
    transcript: str,
) -> tuple[FinalDocument, list[dict[str, Any]]]:
    document_copy = document.model_copy(deep=True)
    claim_lookup = {
        claim.claim_id: claim
        for topic in knowledge.topics
        for claim in topic.claims
        if claim.claim_id
    }
    issues: list[dict[str, Any]] = []

    for item in document_copy.scientific_claims:
        valid_refs = [
            claim_lookup[claim_id]
            for claim_id in item.source_claim_ids
            if claim_id in claim_lookup
        ]
        evidence_parts: list[str] = []
        for claim in valid_refs:
            evidence_parts.append(claim.evidence)
            evidence_parts.extend(claim.additional_evidence)
        if item.evidence:
            evidence_parts.append(item.evidence)
        evidence_text = " ".join(part for part in evidence_parts if part)
        reasons: list[str] = []

        overstated_terms = detect_overstatement(item.claim, evidence_text)
        if overstated_terms:
            reasons.append(
                "claim wording is stronger than supporting evidence: "
                + ", ".join(overstated_terms)
            )

        if evidence_text:
            claim_numbers = numeric_values(item.claim)
            evidence_numbers = numeric_values(evidence_text)
            if claim_numbers and not claim_numbers.issubset(evidence_numbers):
                reasons.append(
                    "numerical values in claim are not present in supporting evidence"
                )
        elif knowledge.topics:
            reasons.append("no supporting evidence text available")

        if knowledge.topics and not valid_refs:
            reasons.append("no valid source claim reference")

        original_type = normalize_whitespace(item.attribution).lower()
        attribution_changed = False
        if original_type in {"verified", "fact", "factual", "confirmed"}:
            item.attribution = "speaker"
            attribution_changed = True
            reasons.append(
                "verified/factual attribution replaced with speaker attribution because independent verification is not established"
            )

        if reasons:
            if not item.qualification:
                item.qualification = (
                    "Speaker-reported claim; not independently verified in the provided transcript."
                )
                if any("stronger than" in r for r in reasons):
                    item.qualification += (
                        " The supporting evidence may not justify the strength of this wording."
                    )
            issues.append(
                {
                    "claim": item.claim,
                    "source_claim_ids": list(item.source_claim_ids),
                    "reasons": reasons,
                    "attribution_changed": attribution_changed,
                    "qualification": item.qualification,
                }
            )

    return document_copy, issues


def sanitize_final_document(
    document: FinalDocument,
    knowledge: ConsolidatedKnowledge,
    metadata: dict[str, Any] | None,
    transcript: str,
) -> tuple[FinalDocument, dict[str, Any]]:
    cleaned, dedupe_report = deduplicate_document_repetition(document)
    cleaned, entity_report = sanitize_document_entities(
        cleaned, knowledge, metadata, transcript
    )
    cleaned, quote_report = sanitize_document_quotes(
        cleaned, knowledge, metadata, transcript
    )
    cleaned, scientific_issues = sanitize_document_scientific_claims(
        cleaned, knowledge, transcript
    )

    report = {
        "repetition": dedupe_report,
        "entities": entity_report,
        "quotes": quote_report,
        "scientific_claims": {
            "issues": scientific_issues,
            "unsupported_or_unqualified_count": len(scientific_issues),
        },
        "repetition_after_sanitization": analyze_document_repetition(cleaned),
    }
    return cleaned, report
