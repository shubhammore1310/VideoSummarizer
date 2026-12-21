from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from consolidation import content_tokens, normalize_whitespace, numeric_values  # noqa: E402
from markdown import DEFAULT_REQUIRED_SECTIONS, validate_markdown  # noqa: E402


QUOTED_RE = re.compile(r'["“](.+?)["”]')
ENTITY_RE = re.compile(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b")


def _normalize(text: str) -> str:
    return normalize_whitespace(text)


def _quote_texts(markdown: str) -> list[str]:
    lines = markdown.splitlines()
    in_quotes_section = False
    collected: list[str] = []

    for line in lines:
        if line.startswith("## "):
            title = line[3:].strip().lower()
            in_quotes_section = title in {"important quotes", "quotes"}
            continue

        if not in_quotes_section:
            continue

        stripped = line.strip()
        if stripped.startswith(">"):
            collected.append(stripped.lstrip("> ").strip())
        else:
            collected.extend(match.group(1) for match in QUOTED_RE.finditer(stripped))

    return [item for item in collected if item]


def _sentence_duplicate_ratio(markdown: str) -> float | None:
    blocks = re.split(r"\n\s*\n", markdown)
    sentences: list[str] = []

    for block in blocks:
        if block.lstrip().startswith("#"):
            continue
        for line in block.splitlines():
            line = re.sub(r"^\s*[-*]\s+", "", line).strip()
            if not line:
                continue
            for sentence in re.split(r"(?<=[.!?])\s+", line):
                sentence = sentence.strip()
                if len(sentence) > 20:
                    sentences.append(sentence.lower())

    if not sentences:
        return None

    seen: set[str] = set()
    duplicates = 0
    for sentence in sentences:
        if sentence in seen:
            duplicates += 1
        else:
            seen.add(sentence)

    return round(duplicates / len(sentences), 4)


def evaluate_document(
    markdown: str,
    transcript: str,
    *,
    latency_s: float | None = None,
) -> dict[str, Any]:
    validation = validate_markdown(
        markdown,
        required_sections=DEFAULT_REQUIRED_SECTIONS,
        has_ocr=False,
    )
    transcript_norm = _normalize(transcript)
    markdown_norm = _normalize(markdown)

    transcript_tokens = content_tokens(transcript)
    markdown_tokens = content_tokens(markdown)
    top_terms = [
        term
        for term, _ in Counter(
            token
            for token in transcript_tokens
            if len(token) > 3 and not token.isdigit()
        ).most_common(30)
    ]
    covered_terms = [term for term in top_terms if term in markdown_tokens]
    key_term_coverage = (
        round(len(covered_terms) / len(top_terms), 4) if top_terms else None
    )

    markdown_numbers = numeric_values(markdown)
    transcript_numbers = numeric_values(transcript)
    supported_numbers = sorted(markdown_numbers & transcript_numbers)
    unsupported_numbers = sorted(markdown_numbers - transcript_numbers)
    numeric_support_ratio = (
        round(len(supported_numbers) / len(markdown_numbers), 4)
        if markdown_numbers
        else None
    )

    quotes = _quote_texts(markdown)
    verified_quotes = [
        quote for quote in quotes if _normalize(quote) in transcript_norm
    ]
    quote_accuracy = (
        round(len(verified_quotes) / len(quotes), 4) if quotes else None
    )

    entities = sorted(set(ENTITY_RE.findall(markdown)))
    entity_tokens_present = []
    for entity in entities:
        tokens = content_tokens(entity)
        if tokens and tokens.issubset(transcript_tokens):
            entity_tokens_present.append(entity)
    entity_support_ratio = (
        round(len(entity_tokens_present) / len(entities), 4)
        if entities
        else None
    )

    transcript_lines = [
        line.strip()
        for line in transcript.splitlines()
        if line.strip()
    ]
    markdown_lines = markdown.lower()

    return {
        "structure": {
            "valid_after_validation": validation.valid,
            "errors": len(validation.errors),
            "warnings": len(validation.warnings),
            "duplicate_headings": len(validation.duplicate_headings),
            "empty_sections": len(validation.empty_sections),
            "malformed_headings": len(validation.malformed_headings),
            "unclosed_code_fences": validation.unclosed_code_fences,
            "missing_sections": list(validation.missing_sections),
            "truncated": validation.truncated,
        },
        "redundancy": {
            "repeated_paragraphs": len(validation.repeated_paragraphs),
            "duplicate_headings": len(validation.duplicate_headings),
            "duplicate_sentence_ratio": _sentence_duplicate_ratio(markdown),
        },
        "factual_consistency_heuristics": {
            "numeric_support_ratio": numeric_support_ratio,
            "supported_numbers": supported_numbers,
            "unsupported_numbers": unsupported_numbers[:50],
            "key_term_coverage_ratio": key_term_coverage,
            "key_terms_checked": len(top_terms),
        },
        "context_preservation": {
            "markdown_content_term_count": len(markdown_tokens),
            "transcript_content_term_count": len(transcript_tokens),
            "transcript_line_count": len(transcript_lines),
            "transcript_line_hits_ignored": 0,
            "markdown_nonempty_lines": sum(
                1 for line in markdown.splitlines() if line.strip()
            ),
            "source_number_count": len(transcript_numbers),
        },
        "quote_accuracy": {
            "quotes_found": len(quotes),
            "quotes_verified_exact": len(verified_quotes),
            "quote_accuracy_ratio": quote_accuracy,
        },
        "entity_accuracy_heuristics": {
            "capitalized_entities_found": len(entities),
            "entities_supported_by_transcript_tokens": len(entity_tokens_present),
            "entity_support_ratio": entity_support_ratio,
            "unsupported_entities": [
                entity for entity in entities if entity not in entity_tokens_present
            ][:50],
        },
        "generation_latency_s": latency_s,
        "note": (
            "Metrics are deterministic heuristics over the transcript and Markdown; "
            "they do not replace human review or semantic LLM judging."
        ),
    }


def _format_value(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _flatten(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flattened: dict[str, Any] = {}
    for key, value in data.items():
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flattened.update(_flatten(value, full_key))
        elif isinstance(value, list):
            flattened[full_key] = len(value)
        else:
            flattened[full_key] = value
    return flattened


def render_report(
    candidate: dict[str, Any],
    baseline: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], str]:
    candidate_flat = _flatten(candidate)
    baseline_flat = _flatten(baseline) if baseline is not None else {}
    keys = list(candidate_flat.keys())

    if baseline is not None:
        keys = sorted(set(keys) | set(baseline_flat.keys()))

    report = {
        "candidate": candidate,
        "baseline": baseline,
        "comparison": {
            key: {
                "baseline": baseline_flat.get(key),
                "candidate": candidate_flat.get(key),
            }
            for key in keys
        },
    }

    lines = ["# Summarization Benchmark Report", ""]

    if baseline is not None:
        lines = [
            "# Summarization Benchmark Report",
            "",
            "| Metric | Baseline | Candidate |",
            "|---|---:|---:|",
        ]
        for key in keys:
            lines.append(
                f"| `{key}` | {_format_value(baseline_flat.get(key))} | "
                f"{_format_value(candidate_flat.get(key))} |"
            )
    else:
        lines = ["# Summarization Benchmark Report", "", "| Metric | Candidate |", "|---|---:|"]
        for key in keys:
            lines.append(f"| `{key}` | {_format_value(candidate_flat.get(key))} |")

    lines.extend(
        [
            "",
            "Heuristic metrics only; inspect outputs manually for semantic quality.",
            "",
        ]
    )
    return report, "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare summarization Markdown outputs against a transcript."
    )
    parser.add_argument("--transcript", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--candidate-latency", type=float, default=None)
    parser.add_argument("--baseline-latency", type=float, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-md", type=Path, default=None)
    args = parser.parse_args()

    transcript = args.transcript.read_text(encoding="utf-8")
    candidate_md = args.candidate.read_text(encoding="utf-8")
    baseline_md = (
        args.baseline.read_text(encoding="utf-8")
        if args.baseline is not None
        else None
    )

    candidate = evaluate_document(
        candidate_md,
        transcript,
        latency_s=args.candidate_latency,
    )
    baseline = (
        evaluate_document(
            baseline_md,
            transcript,
            latency_s=args.baseline_latency,
        )
        if baseline_md is not None
        else None
    )

    report, markdown_report = render_report(candidate, baseline)
    print(markdown_report)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(markdown_report, encoding="utf-8")


if __name__ == "__main__":
    main()
