from __future__ import annotations

import re
from typing import Any

from consolidation import content_tokens, normalize_whitespace, numeric_values
from quality import (
    analyze_document_repetition,
    analyze_markdown_repetition,
    detect_overstatement,
)
from schemas import ConsolidatedKnowledge, FinalDocument


RECOMMENDATION_CUE_RE = re.compile(
    r"\b(?:should|recommend(?:s|ed|ation)?|suggest(?:s|ed)?|use|avoid|try|start|"
    r"practice|plan|consider|schedule|separate|implement|focus on|set|remove|block|stop)\b",
    re.IGNORECASE,
)
METHOD_CUE_RE = re.compile(
    r"\b(?:method|methodology|procedure|protocol|technique|approach|experiment|"
    r"study|participants|intervention|measurement|measured|assessment|survey|"
    r"randomi[sz]ed|trial|steps?|framework|exercise)\b",
    re.IGNORECASE,
)
LIMITATION_CUE_RE = re.compile(
    r"\b(?:limitations?|caveats?|weakness(?:es)?|small sample|sample size|cannot|"
    r"can't|may not|not proven|unproven|uncertain|bias|self-report|short-term|"
    r"generali[sz](?:e|es|ed|ation)|confound(?:s|ed)?)\b",
    re.IGNORECASE,
)


def _as_knowledge(knowledge: ConsolidatedKnowledge | dict[str, Any]) -> ConsolidatedKnowledge:
    if isinstance(knowledge, ConsolidatedKnowledge):
        return knowledge
    return ConsolidatedKnowledge.model_validate(knowledge)


def _norm(text: str) -> str:
    return " ".join(normalize_whitespace(text).lower().split())


def _normalized_phrase(text: str) -> str:
    return normalize_whitespace(text).lower()


def _numbers(text: str) -> set[str]:
    return numeric_values(text)


def _status_against_markdown(
    text: str,
    markdown_norm: str,
    markdown_tokens: set[str],
    markdown_numbers: set[str],
) -> tuple[str, str]:
    normalized = _norm(text)
    if normalized and normalized in markdown_norm:
        return "covered", "exact_text_match"

    tokens = content_tokens(text)
    if tokens:
        token_coverage = len(tokens & markdown_tokens) / len(tokens)
        numbers = _numbers(text)
        numbers_ok = not numbers or numbers.issubset(markdown_numbers)
        if token_coverage >= 0.80 and numbers_ok:
            return "potentially_covered", "lexical_heuristic"

    return "missing", "no_match"


def build_coverage_target(
    knowledge: ConsolidatedKnowledge | dict[str, Any],
) -> dict[str, Any]:
    knowledge = _as_knowledge(knowledge)

    topics: list[dict[str, Any]] = []
    claims: list[dict[str, Any]] = []
    numerical_findings: list[dict[str, Any]] = []
    examples: list[dict[str, Any]] = []
    methods: list[dict[str, Any]] = []
    recommendations: list[dict[str, Any]] = []
    limitations: list[dict[str, Any]] = []

    claim_seq = 0
    example_seq = 0
    method_seq = 0
    recommendation_seq = 0
    limitation_seq = 0

    def add_unique(target: list[dict[str, Any]], item: dict[str, Any]) -> None:
        key = _norm(item["text"])
        for existing in target:
            if _norm(existing["text"]) == key:
                if item.get("claim_id") and not existing.get("claim_id"):
                    existing["claim_id"] = item["claim_id"]
                    existing["source"] = item.get("source", existing.get("source"))
                return
        target.append(item)

    for topic_index, topic in enumerate(knowledge.topics, start=1):
        topic_id = f"topic_{topic_index:03d}"
        topic_claim_ids: list[str] = []

        for claim in topic.claims:
            claim_seq += 1
            claim_id = claim.claim_id or f"claim_auto_{claim_seq:03d}"
            topic_claim_ids.append(claim_id)
            claim_type = normalize_whitespace(claim.claim_type).lower() or "statement"
            nums = sorted(set(claim.numerical_values) | _numbers(claim.text))
            evidence = claim.evidence

            claims.append(
                {
                    "claim_id": claim_id,
                    "text": claim.text,
                    "claim_type": claim_type,
                    "attribution": claim.attribution,
                    "evidence": evidence,
                    "timestamp": claim.timestamp,
                    "chunk_id": claim.chunk_id,
                    "source_chunk_ids": list(claim.source_chunk_ids),
                    "numerical_values": nums,
                    "entities": list(claim.entities),
                    "topic": topic.name,
                    "topic_id": topic_id,
                }
            )

            if nums:
                numerical_findings.append(
                    {
                        "finding_id": f"numerical_{len(numerical_findings) + 1:03d}",
                        "claim_id": claim_id,
                        "text": claim.text,
                        "numerical_values": nums,
                        "topic": topic.name,
                    }
                )

            combined_text = f"{claim.text} {evidence}"
            if claim_type == "recommendation" or RECOMMENDATION_CUE_RE.search(combined_text):
                add_unique(
                    recommendations,
                    {
                        "recommendation_id": f"rec_auto_{len(recommendations) + 1:03d}",
                        "text": claim.text,
                        "recommendation_type": "general",
                        "claim_id": claim_id,
                        "topic": topic.name,
                        "source": "claim",
                    },
                )

            if claim_type in {"method", "procedure"} or METHOD_CUE_RE.search(combined_text):
                add_unique(
                    methods,
                    {
                        "method_id": f"method_auto_{len(methods) + 1:03d}",
                        "text": claim.text,
                        "claim_id": claim_id,
                        "topic": topic.name,
                        "source": "claim",
                    },
                )

            if claim_type == "limitation" or LIMITATION_CUE_RE.search(combined_text):
                add_unique(
                    limitations,
                    {
                        "limitation_id": f"limitation_auto_{len(limitations) + 1:03d}",
                        "text": claim.text,
                        "claim_id": claim_id,
                        "topic": topic.name,
                        "source": "claim",
                    },
                )

        for example_text in topic.examples:
            example_seq += 1
            if normalize_whitespace(example_text):
                examples.append(
                    {
                        "example_id": f"example_{example_seq:03d}",
                        "topic": topic.name,
                        "topic_id": topic_id,
                        "text": normalize_whitespace(example_text),
                        "claim_ids": list(topic_claim_ids),
                    }
                )

        for method_text in getattr(topic, "methods", []) or []:
            method_seq += 1
            if normalize_whitespace(method_text):
                add_unique(
                    methods,
                    {
                        "method_id": f"method_{method_seq:03d}",
                        "text": normalize_whitespace(method_text),
                        "claim_id": None,
                        "topic": topic.name,
                        "topic_id": topic_id,
                        "source": "topic",
                    },
                )

        for recommendation in topic.recommendations:
            recommendation_seq += 1
            recommendation_text = normalize_whitespace(
                getattr(recommendation, "text", recommendation)
            )
            if recommendation_text:
                add_unique(
                    recommendations,
                    {
                        "recommendation_id": f"rec_{recommendation_seq:03d}",
                        "text": recommendation_text,
                        "recommendation_type": getattr(
                            recommendation, "recommendation_type", "general"
                        ),
                        "evidence": getattr(recommendation, "evidence", ""),
                        "source_claim_ids": list(
                            getattr(recommendation, "source_claim_ids", []) or []
                        ),
                        "claim_id": None,
                        "topic": topic.name,
                        "topic_id": topic_id,
                        "source": "topic",
                    },
                )

        for limitation_text in getattr(topic, "limitations", []) or []:
            limitation_seq += 1
            if normalize_whitespace(limitation_text):
                add_unique(
                    limitations,
                    {
                        "limitation_id": f"limitation_{limitation_seq:03d}",
                        "text": normalize_whitespace(limitation_text),
                        "claim_id": None,
                        "topic": topic.name,
                        "topic_id": topic_id,
                        "source": "topic",
                    },
                )

        topics.append(
            {
                "topic_id": topic_id,
                "name": topic.name,
                "explanation": topic.explanation,
                "claim_ids": topic_claim_ids,
                "has_numerical": any(claim["numerical_values"] for claim in claims if claim["topic_id"] == topic_id),
                "has_examples": bool(topic.examples),
                "has_methods": bool(getattr(topic, "methods", []) or []),
                "has_recommendations": bool(topic.recommendations),
                "has_limitations": bool(getattr(topic, "limitations", []) or []),
            }
        )

    return {
        "topics": topics,
        "claims": claims,
        "numerical_findings": numerical_findings,
        "examples": examples,
        "methods": methods,
        "recommendations": recommendations,
        "limitations": limitations,
    }


def _document_reference_ids(document: FinalDocument) -> dict[str, list[str]]:
    references: dict[str, list[str]] = {
        "key_insights": [],
        "detailed_notes": [],
        "scientific_claims": [],
        "important_quotes": [],
    }

    def add(section: str, ids: list[str]) -> None:
        for claim_id in ids:
            if claim_id and claim_id not in references[section]:
                references[section].append(claim_id)

    for insight in document.key_insights:
        add("key_insights", insight.source_claim_ids)
    for note in document.detailed_notes:
        add("detailed_notes", note.source_claim_ids)
    for claim in document.scientific_claims:
        add("scientific_claims", claim.source_claim_ids)
    for quote in document.important_quotes:
        add("important_quotes", quote.source_claim_ids)

    return references


def _check_unsupported_final_claims(
    document: FinalDocument | None,
    knowledge: ConsolidatedKnowledge,
    transcript: str | None,
) -> list[dict[str, Any]]:
    if document is None:
        return []

    claim_lookup = {
        claim.claim_id: claim
        for topic in knowledge.topics
        for claim in topic.claims
        if claim.claim_id
    }
    valid_ids = set(claim_lookup)
    issues: list[dict[str, Any]] = []

    for section, items in (
        ("key_insights", [
            (item.explanation, item.source_claim_ids, item.title)
            for item in document.key_insights
        ]),
        ("detailed_notes", [
            (item.content, item.source_claim_ids, item.topic)
            for item in document.detailed_notes
        ]),
        ("scientific_claims", [
            (item.claim, item.source_claim_ids, item.claim)
            for item in document.scientific_claims
        ]),
    ):
        for text, source_ids, label in items:
            invalid_ids = [claim_id for claim_id in source_ids if claim_id not in valid_ids]
            if invalid_ids:
                issues.append(
                    {
                        "section": section,
                        "label": label,
                        "text": text,
                        "source_claim_ids": list(source_ids),
                        "reason": "unknown source claim ID(s): " + ", ".join(invalid_ids),
                    }
                )
            if section == "scientific_claims":
                refs = [claim_lookup[cid] for cid in source_ids if cid in claim_lookup]
                evidence_text = " ".join(
                    [
                        *(claim.evidence for claim in refs),
                        *(item for claim in refs for item in claim.additional_evidence),
                    ]
                ).strip()
                if not evidence_text and transcript:
                    evidence_text = transcript
                compare_evidence = evidence_text or (transcript or "")
                reasons: list[str] = []
                strong_terms = detect_overstatement(text, compare_evidence)
                if strong_terms:
                    reasons.append(
                        "claim wording is stronger than transcript evidence: "
                        + ", ".join(strong_terms)
                    )
                numbers = _numbers(text)
                if evidence_text and numbers and not numbers.issubset(_numbers(evidence_text)):
                    reasons.append("numeric values are absent from supporting evidence")
                if knowledge.topics and not refs and not source_ids:
                    reasons.append("scientific claim has no source claim reference")
                if reasons:
                    issues.append(
                        {
                            "section": section,
                            "label": label,
                            "text": text,
                            "source_claim_ids": list(source_ids),
                            "reason": "; ".join(reasons),
                        }
                    )

    return issues


def evaluate_coverage(
    document: FinalDocument | None,
    markdown: str,
    knowledge: ConsolidatedKnowledge | dict[str, Any],
    *,
    transcript: str | None = None,
) -> dict[str, Any]:
    knowledge = _as_knowledge(knowledge)
    target = build_coverage_target(knowledge)
    markdown_norm = _norm(markdown)
    markdown_tokens = content_tokens(markdown)
    markdown_numbers = _numbers(markdown)

    references = _document_reference_ids(document) if document else {
        "key_insights": [],
        "detailed_notes": [],
        "scientific_claims": [],
        "important_quotes": [],
    }
    used_ids = {claim_id for ids in references.values() for claim_id in ids}
    valid_claim_ids = {claim["claim_id"] for claim in target["claims"]}

    claim_coverage: list[dict[str, Any]] = []
    claim_status: dict[str, str] = {}

    for claim in target["claims"]:
        claim_id = claim["claim_id"]
        if claim_id in used_ids and claim_id in valid_claim_ids:
            status, method = "covered", "source_claim_id"
        else:
            status, method = _status_against_markdown(
                claim["text"],
                markdown_norm,
                markdown_tokens,
                markdown_numbers,
            )
            if status == "missing" and claim.get("evidence"):
                evidence = normalize_whitespace(claim["evidence"])
                if len(evidence) >= 20 and _norm(evidence) in markdown_norm:
                    status, method = "covered", "exact_evidence_text"

        claim_status[claim_id] = status
        claim_coverage.append(
            {
                "claim_id": claim_id,
                "text": claim["text"],
                "topic": claim["topic"],
                "status": status,
                "method": method,
                "numerical_values": claim["numerical_values"],
            }
        )

    def status_for_item(text: str) -> tuple[str, str]:
        return _status_against_markdown(
            text,
            markdown_norm,
            markdown_tokens,
            markdown_numbers,
        )

    topic_results: list[dict[str, Any]] = []
    for topic in target["topics"]:
        claim_ids = topic["claim_ids"]
        statuses = [claim_status.get(cid, "missing") for cid in claim_ids]
        if any(status == "covered" for status in statuses):
            status, method = "covered", "source_claim_id"
        elif any(status == "potentially_covered" for status in statuses):
            status, method = "potentially_covered", "lexical_heuristic"
        elif not claim_ids:
            status, method = status_for_item(topic["name"])
        else:
            name_status, name_method = status_for_item(topic["name"])
            status, method = (name_status, name_method) if name_status != "missing" else ("missing", "no_match")

        topic_results.append(
            {
                "topic_id": topic["topic_id"],
                "name": topic["name"],
                "claim_ids": claim_ids,
                "status": status,
                "method": method,
            }
        )

    numerical_results: list[dict[str, Any]] = []
    for finding in target["numerical_findings"]:
        status = claim_status.get(finding["claim_id"], "missing")
        numerical_results.append(
            {
                **finding,
                "status": status,
                "method": "source_claim_id" if status == "covered" and finding["claim_id"] in used_ids else "text_match",
            }
        )

    def evaluate_collection(items: list[dict[str, Any]], key_field: str) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for item in items:
            status, method = status_for_item(item["text"])
            if item.get("claim_id") and item["claim_id"] in used_ids and status == "missing":
                status, method = "potentially_covered", "source_claim_id"
            results.append(
                {
                    key_field: item[key_field],
                    "text": item["text"],
                    "topic": item.get("topic"),
                    "claim_id": item.get("claim_id"),
                    "status": status,
                    "method": method,
                }
            )
        return results

    example_results = evaluate_collection(target["examples"], "example_id")
    method_results = evaluate_collection(target["methods"], "method_id")
    recommendation_results = evaluate_collection(target["recommendations"], "recommendation_id")
    limitation_results = evaluate_collection(target["limitations"], "limitation_id")

    unsupported_final_claims = _check_unsupported_final_claims(
        document,
        knowledge,
        transcript,
    )
    if document is not None:
        repetition = analyze_document_repetition(document)
    else:
        repetition = analyze_markdown_repetition(markdown)

    def missing(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                key: value
                for key, value in item.items()
                if key in {
                    "claim_id", "topic_id", "name", "text", "topic",
                    "example_id", "method_id", "recommendation_id", "limitation_id",
                    "finding_id", "numerical_values", "status", "method",
                    "recommendation_type", "evidence", "source_claim_ids",
                    "claim_ids",
                }
            }
            for item in items
            if item["status"] == "missing"
        ]

    missing_report = {
        "topics": missing(topic_results),
        "claims": missing(claim_coverage),
        "numerical_findings": missing(numerical_results),
        "examples": missing(example_results),
        "methods": missing(method_results),
        "recommendations": missing(recommendation_results),
        "limitations": missing(limitation_results),
    }

    def count_status(items: list[dict[str, Any]], status: str) -> int:
        return sum(1 for item in items if item["status"] == status)

    coverage_ok = all(not values for values in missing_report.values())

    summary = {
        "total_topics": len(topic_results),
        "topics_represented": count_status(topic_results, "covered"),
        "topics_potentially_represented": count_status(topic_results, "potentially_covered"),
        "topics_missing": count_status(topic_results, "missing"),
        "important_claims_total": len(claim_coverage),
        "important_claims_retained": count_status(claim_coverage, "covered"),
        "important_claims_potentially_covered": count_status(claim_coverage, "potentially_covered"),
        "important_claims_missing": count_status(claim_coverage, "missing"),
        "numerical_findings_total": len(numerical_results),
        "numerical_findings_retained": count_status(numerical_results, "covered"),
        "numerical_findings_missing": count_status(numerical_results, "missing"),
        "examples_total": len(example_results),
        "examples_retained": count_status(example_results, "covered"),
        "examples_missing": count_status(example_results, "missing"),
        "methods_total": len(method_results),
        "methods_retained": count_status(method_results, "covered"),
        "methods_missing": count_status(method_results, "missing"),
        "recommendations_total": len(recommendation_results),
        "recommendations_retained": count_status(recommendation_results, "covered"),
        "recommendations_missing": count_status(recommendation_results, "missing"),
        "limitations_total": len(limitation_results),
        "limitations_retained": count_status(limitation_results, "covered"),
        "limitations_missing": count_status(limitation_results, "missing"),
        "important_claims_retained_ratio": (
            round(count_status(claim_coverage, "covered") / len(claim_coverage), 4)
            if claim_coverage
            else 1.0
        ),
        "recommendations_retained_ratio": (
            round(count_status(recommendation_results, "covered") / len(recommendation_results), 4)
            if recommendation_results
            else 1.0
        ),
        "unsupported_final_claims": len(unsupported_final_claims),
        "repeated_content": repetition.get("repeated_content_count", 0),
        "coverage_ok": coverage_ok,
        "coverage_method_note": (
            "Claims use source_claim_id or exact text matches; lexical_heuristic matches "
            "are reported as potentially covered, not proof of semantic coverage."
        ),
    }

    return {
        "summary": summary,
        "missing": missing_report,
        "claim_coverage": claim_coverage,
        "topics": topic_results,
        "numerical_findings": numerical_results,
        "examples": example_results,
        "methods": method_results,
        "recommendations": recommendation_results,
        "limitations": limitation_results,
        "unsupported_final_claims": unsupported_final_claims,
        "repetition": repetition,
        "document_references": references,
    }


def build_provenance(
    document: FinalDocument | None,
    knowledge: ConsolidatedKnowledge | dict[str, Any],
    metadata: dict[str, Any] | None,
    grounding_report: dict[str, Any] | None,
    coverage_report: dict[str, Any] | None,
    quality_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    knowledge = _as_knowledge(knowledge)
    claims = []
    topics = []

    for topic in knowledge.topics:
        topic_claims = []
        for claim in topic.claims:
            item = {
                "claim_id": claim.claim_id,
                "text": claim.text,
                "claim_type": claim.claim_type,
                "attribution": claim.attribution,
                "evidence": claim.evidence,
                "additional_evidence": list(claim.additional_evidence),
                "timestamp": claim.timestamp,
                "source_timestamps": list(claim.source_timestamps),
                "chunk_id": claim.chunk_id,
                "source_chunk_ids": list(claim.source_chunk_ids),
                "numerical_values": list(claim.numerical_values),
                "entities": list(claim.entities),
                "confidence": claim.confidence,
            }
            claims.append(item)
            topic_claims.append(claim.claim_id)

        topics.append(
            {
                "name": topic.name,
                "explanation": topic.explanation,
                "claim_ids": topic_claims,
                "examples": list(topic.examples),
                "methods": list(getattr(topic, "methods", []) or []),
                "recommendations": [
                    item.model_dump() if hasattr(item, "model_dump") else item
                    for item in topic.recommendations
                ],
                "limitations": list(getattr(topic, "limitations", []) or []),
            }
        )

    quotes = [
        {
            "text": quote.text,
            "timestamp": quote.timestamp,
            "speaker": quote.speaker,
            "chunk_id": quote.chunk_id,
            "source_chunk_ids": list(quote.source_chunk_ids),
        }
        for quote in knowledge.quotes
    ]

    document_references = _document_reference_ids(document) if document else {}

    return {
        "metadata": metadata or {},
        "claims": claims,
        "topics": topics,
        "quotes": quotes,
        "document_references": document_references,
        "grounding_summary": (grounding_report or {}).get("summary", {}),
        "coverage_summary": (coverage_report or {}).get("summary", {}),
        "quality_summary": quality_report or {},
    }
