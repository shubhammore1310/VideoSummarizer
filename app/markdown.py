from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path


DEFAULT_REQUIRED_SECTIONS = [
    "Executive Summary",
    "Key Insights",
    "Detailed Notes",
    "Final Takeaways",
]

OCR_SECTION_TITLES = {
    "additional visual information",
    "ocr-only content",
    "ocr content",
}

HEADING_RE = re.compile(r"^(#{1,6})(?:\s+(.*?))?\s*#*\s*$")
MALFORMED_HEADING_RE = re.compile(r"^(#{1,6})([^\s#].*)$")
TRAILING_INCOMPLETE_WORDS_RE = re.compile(
    r"(?:\b(?:and|or|but|the|of|to|with|for|because|which|that|is|are)|[:,;(\-])\s*$",
    re.IGNORECASE,
)
PLACEHOLDER_SECTION_RE = re.compile(
    r"^(?:none|n/a|not applicable|no\b.*\b(?:found|provided|available|extracted|mentioned|contained|present|detected|quotes?)\b.*)$",
    re.IGNORECASE,
)
INTERNAL_ID_LINE_RE = re.compile(
    r"^\s*[-*]\s*(?:\*\*)?(?:chunk id|source chunk ids?)(?:\*\*)?\s*:",
    re.IGNORECASE,
)
CLAIM_COMMENT_RE = re.compile(r"\s*<!--\s*claims?\s*:.*?-->", re.IGNORECASE)


@dataclass
class MarkdownValidation:
    duplicate_headings: list[str] = field(default_factory=list)
    empty_sections: list[str] = field(default_factory=list)
    incomplete_headings: list[str] = field(default_factory=list)
    malformed_headings: list[str] = field(default_factory=list)
    repeated_paragraphs: list[str] = field(default_factory=list)
    unclosed_code_fences: bool = False
    missing_sections: list[str] = field(default_factory=list)
    unexpected_ocr_section: bool = False
    truncated: bool = False
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return not self.errors and not self.warnings

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["valid"] = self.valid
        return data


def strip_code_fence(text: str) -> str:
    text = text.strip()

    if not text.startswith("```"):
        return text

    lines = text.splitlines()

    if lines and lines[0].strip().startswith("```"):
        lines = lines[1:]

    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]

    return "\n".join(lines).strip()


def normalize_markdown(text: str) -> str:
    text = strip_code_fence(text)
    return text.rstrip() + "\n"


def _heading_title_key(title: str) -> str:
    return " ".join(title.strip().rstrip(":").lower().split())


def _is_fence(line: str) -> bool:
    return line.strip().startswith("```")


def _has_unclosed_code_fence(lines: list[str]) -> bool:
    open_fence = False
    for line in lines:
        if _is_fence(line):
            open_fence = not open_fence
    return open_fence


def _is_placeholder_block(block: str) -> bool:
    text = block.strip()
    text = re.sub(r"^[-*]\s+", "", text)
    text = text.strip("*_ ")
    if not text or len(text) > 240:
        return False
    return bool(PLACEHOLDER_SECTION_RE.match(text))


def _has_substantive_content(body_lines: list[str]) -> bool:
    for line in body_lines:
        if not line.strip() or HEADING_RE.match(line):
            continue
        if not _is_placeholder_block(line):
            return True
    return False


def _normalize_blocks(lines: list[str]) -> list[str]:
    blocks: list[str] = []
    current: list[str] = []
    in_fence = False

    def flush() -> None:
        if not current:
            return
        while current and not current[-1].strip():
            current.pop()
        while current and not current[0].strip():
            current.pop(0)
        if current:
            blocks.append("\n".join(current))
        current.clear()

    for line in lines:
        if _is_fence(line):
            in_fence = not in_fence
            current.append(line)
            continue

        if not line.strip() and not in_fence:
            flush()
        else:
            current.append(line)

    flush()
    return blocks


def validate_markdown(
    text: str,
    *,
    required_sections: list[str] | None = None,
    has_ocr: bool = False,
    is_truncated: bool = False,
) -> MarkdownValidation:
    raw = strip_code_fence(text or "")
    lines = raw.splitlines()
    validation = MarkdownValidation()

    headings: list[tuple[int, int, str]] = []
    in_fence = False

    for line_no, line in enumerate(lines, start=1):
        if _is_fence(line):
            in_fence = not in_fence
            continue

        if in_fence:
            continue

        malformed = MALFORMED_HEADING_RE.match(line)
        if malformed:
            validation.malformed_headings.append(line)
            validation.incomplete_headings.append(line)
            continue

        match = HEADING_RE.match(line)
        if not match:
            continue

        level = len(match.group(1))
        title = (match.group(2) or "").strip()

        if not title:
            validation.incomplete_headings.append(line)
            continue

        headings.append((line_no, level, title))

    seen_headings: set[tuple[int, str]] = set()
    for _, level, title in headings:
        key = (level, _heading_title_key(title))
        if key in seen_headings:
            validation.duplicate_headings.append(title)
        else:
            seen_headings.add(key)

    for index, (line_no, level, title) in enumerate(headings):
        next_boundary = len(lines)
        for later_line, later_level, _ in headings[index + 1 :]:
            if later_level <= level:
                next_boundary = later_line - 1
                break

        body_lines = lines[line_no:next_boundary]
        has_content = _has_substantive_content(body_lines)

        if not has_content and level >= 2:
            validation.empty_sections.append(title)

    seen_paragraphs: set[str] = set()
    for block in _normalize_blocks(lines):
        if all(_is_fence(line) or HEADING_RE.match(line) for line in block.splitlines()):
            continue
        normalized = " ".join(block.lower().split())
        if len(normalized) < 40:
            continue
        if normalized in seen_paragraphs:
            validation.repeated_paragraphs.append(block[:120])
        else:
            seen_paragraphs.add(normalized)

    validation.unclosed_code_fences = _has_unclosed_code_fence(lines)

    required = (
        DEFAULT_REQUIRED_SECTIONS
        if required_sections is None
        else required_sections
    )
    level_two_titles = {
        _heading_title_key(title)
        for _, level, title in headings
        if level == 2
    }
    for section in required:
        if _heading_title_key(section) not in level_two_titles:
            validation.missing_sections.append(section)

    if not has_ocr:
        if any(
            _heading_title_key(title) in OCR_SECTION_TITLES
            for _, _, title in headings
        ):
            validation.unexpected_ocr_section = True

    validation.truncated = bool(is_truncated)

    if not validation.truncated:
        non_empty_lines = [line for line in lines if line.strip()]
        if non_empty_lines:
            last = non_empty_lines[-1].strip()
            if HEADING_RE.match(last) or MALFORMED_HEADING_RE.match(last):
                validation.truncated = True
            elif TRAILING_INCOMPLETE_WORDS_RE.search(last):
                validation.truncated = True

    if validation.duplicate_headings:
        validation.errors.append("Duplicate section headings detected.")
    if validation.empty_sections:
        validation.errors.append("Empty sections detected.")
    if validation.incomplete_headings:
        validation.errors.append("Incomplete or malformed headings detected.")
    if validation.unclosed_code_fences:
        validation.errors.append("Unclosed code fence detected.")
    if validation.truncated:
        validation.errors.append("Unexpected truncation detected.")
    if validation.repeated_paragraphs:
        validation.warnings.append("Repeated paragraphs detected.")
    if validation.missing_sections:
        validation.warnings.append("Required sections are missing.")
    if validation.unexpected_ocr_section:
        validation.warnings.append("OCR section present without OCR input.")

    return validation


def _parse_level_lines(lines: list[str]) -> tuple[list[str], list[dict[str, object]]]:
    preamble: list[str] = []
    sections: list[dict[str, object]] = []
    current: dict[str, object] | None = None
    in_fence = False

    for line in lines:
        if _is_fence(line):
            in_fence = not in_fence

        match = HEADING_RE.match(line) if not in_fence else None
        level = len(match.group(1)) if match else None
        title = (match.group(2) or "").strip() if match else ""

        if match and level is not None and level <= 2:
            current = {
                "level": level,
                "title": title,
                "heading_line": line,
                "body": [],
            }
            sections.append(current)
        elif current is not None:
            current["body"].append(line)
        else:
            preamble.append(line)

    return preamble, sections


def _clean_body_blocks(
    body_lines: list[str],
    seen_paragraphs: set[str],
    removed_repeats: list[str],
) -> list[str]:
    kept: list[str] = []

    for block in _normalize_blocks(body_lines):
        block_lines = block.splitlines()
        if all(_is_fence(line) or HEADING_RE.match(line) for line in block_lines):
            kept.append(block)
            continue

        if _is_placeholder_block(block):
            continue

        normalized = " ".join(block.lower().split())
        if len(normalized) >= 40 and normalized in seen_paragraphs:
            removed_repeats.append(block[:120])
            continue

        if len(normalized) >= 40:
            seen_paragraphs.add(normalized)

        kept.append(block)

    return kept


def fix_markdown(
    text: str,
    *,
    required_sections: list[str] | None = None,
    has_ocr: bool = False,
    is_truncated: bool = False,
    include_claim_ids: bool = False,
) -> tuple[str, MarkdownValidation]:
    raw = strip_code_fence(text or "")
    lines: list[str] = []
    in_fence = False

    for line in raw.splitlines():
        if _is_fence(line):
            in_fence = not in_fence
            lines.append(line)
            continue

        if not in_fence:
            if not include_claim_ids:
                line = CLAIM_COMMENT_RE.sub("", line).rstrip()
            if INTERNAL_ID_LINE_RE.match(line):
                continue

            malformed = MALFORMED_HEADING_RE.match(line)
            if malformed:
                line = f"{malformed.group(1)} {malformed.group(2).strip()}"

            heading = HEADING_RE.match(line)
            if heading and not (heading.group(2) or "").strip():
                continue

        lines.append(line)

    if _has_unclosed_code_fence(lines):
        lines.append("```")

    preamble, sections = _parse_level_lines(lines)

    merged_sections: list[dict[str, object]] = []
    seen_section_keys: dict[tuple[int, str], dict[str, object]] = {}

    for section in sections:
        level = int(section["level"])
        title = str(section["title"])
        key = (level, _heading_title_key(title))

        if key in seen_section_keys:
            target = seen_section_keys[key]
            target_body = list(target["body"])
            existing_blocks = {
                " ".join(block.lower().split())
                for block in _normalize_blocks(target_body)
            }
            for block in _normalize_blocks(list(section["body"])):
                normalized = " ".join(block.lower().split())
                if normalized and normalized not in existing_blocks:
                    target_body.extend(["", block])
                    existing_blocks.add(normalized)
            target["body"] = target_body
            continue

        if not has_ocr and _heading_title_key(title) in OCR_SECTION_TITLES:
            continue

        seen_section_keys[key] = section
        merged_sections.append(section)

    seen_paragraphs: set[str] = set()
    removed_repeats: list[str] = []
    output_sections: list[str] = []

    for section in merged_sections:
        level = int(section["level"])
        title = str(section["title"])
        body_blocks = _clean_body_blocks(
            list(section["body"]),
            seen_paragraphs,
            removed_repeats,
        )

        if level >= 2 and not any(block.strip() for block in body_blocks):
            continue

        heading_line = f"{'#' * level} {title}"

        if body_blocks:
            output_sections.append(heading_line + "\n\n" + "\n\n".join(body_blocks))
        else:
            output_sections.append(heading_line)

    preamble_text = "\n".join(preamble).strip()
    parts: list[str] = []

    if preamble_text:
        parts.append(preamble_text)
    parts.extend(output_sections)

    fixed = "\n\n".join(parts).strip()
    fixed = fixed.rstrip() + "\n"

    validation = validate_markdown(
        fixed,
        required_sections=required_sections,
        has_ocr=has_ocr,
        is_truncated=is_truncated,
    )

    return fixed, validation


def write_markdown(text: str, output_path: Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(normalize_markdown(text), encoding="utf-8")
    return output_path


def _render_source_comment(source_claim_ids: list[str]) -> str:
    ids = [item.strip() for item in source_claim_ids if item and item.strip()]
    if not ids:
        return ""
    return " <!-- claims: " + ", ".join(ids) + " -->"


def _unique_items(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        cleaned = normalize_whitespace(item) if "normalize_whitespace" in globals() else " ".join(str(item).split()).strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(cleaned)
    return result


def render_final_document(
    document,
    *,
    has_ocr: bool = False,
    include_claim_ids: bool = False,
) -> str:
    """Deterministically render a validated FinalDocument into Markdown."""

    from quality import deduplicate_document_repetition

    document, _ = deduplicate_document_repetition(document)
    sections: list[tuple[str, list[str]]] = []
    title = " ".join(str(getattr(document, "title", "")).split()).strip() or "Video Summary"

    executive_summary = str(getattr(document, "executive_summary", "")).strip()
    if executive_summary:
        sections.append(("Executive Summary", [executive_summary]))

    insight_lines: list[str] = []
    seen_insights: set[str] = set()
    for insight in getattr(document, "key_insights", []):
        title_text = " ".join(str(insight.title).split()).strip()
        explanation = " ".join(str(insight.explanation).split()).strip()
        if not title_text and not explanation:
            continue
        line = (
            f"- **{title_text}**: {explanation}"
            if title_text and explanation
            else f"- {title_text or explanation}"
        )
        key = line.lower()
        if key in seen_insights:
            continue
        seen_insights.add(key)
        insight_lines.append(
            line + (
                _render_source_comment(insight.source_claim_ids)
                if include_claim_ids
                else ""
            )
        )
    if insight_lines:
        sections.append(("Key Insights", insight_lines))

    detailed_blocks: list[str] = []
    topics: dict[str, dict[str, object]] = {}
    order: list[str] = []
    for note in getattr(document, "detailed_notes", []):
        topic = " ".join(str(note.topic).split()).strip() or "General Notes"
        content = " ".join(str(note.content).split()).strip()
        if not content:
            continue
        key = " ".join(topic.lower().split())
        if key not in topics:
            topics[key] = {
                "topic": topic,
                "contents": [],
                "sources": [],
            }
            order.append(key)
        contents = topics[key]["contents"]
        if content not in contents:
            contents.append(content)
        sources = topics[key]["sources"]
        for claim_id in note.source_claim_ids:
            if claim_id not in sources:
                sources.append(claim_id)
    for key in order:
        item = topics[key]
        topic = str(item["topic"])
        contents = list(item["contents"])
        sources = list(item["sources"])
        block_lines = [f"### {topic}"]
        for index, content in enumerate(contents):
            if index:
                block_lines.append("")
            block_lines.append(content)
        if sources and include_claim_ids:
            block_lines.append("")
            block_lines.append(_render_source_comment(sources).strip())
        detailed_blocks.append("\n".join(block_lines))
    if detailed_blocks:
        sections.append(("Detailed Notes", ["\n\n".join(detailed_blocks)]))

    scientific_lines: list[str] = []
    for item in getattr(document, "scientific_claims", []):
        claim = " ".join(str(item.claim).split()).strip()
        if not claim:
            continue
        explanation = " ".join(str(item.explanation).split()).strip()
        study_details = " ".join(str(getattr(item, "study_details", "")).split()).strip()
        qualification = " ".join(str(getattr(item, "qualification", "")).split()).strip()
        limitations = [
            " ".join(str(value).split()).strip()
            for value in (getattr(item, "limitations", []) or [])
            if str(value).strip()
        ]
        attribution_raw = " ".join(
            str(getattr(item, "attribution", "speaker") or "speaker").split()
        ).strip().lower()
        label = (
            "Research finding reported in video"
            if attribution_raw in {"research", "research_finding", "study"}
            else "Speaker-reported claim"
            if attribution_raw not in {"video", "title"}
            else "Claim reported in video"
        )
        suffix_parts: list[str] = []
        if item.timestamp is not None:
            suffix_parts.append(f"timestamp {float(item.timestamp):.2f}s")
        suffix = f" ({', '.join(suffix_parts)})" if suffix_parts else ""
        line = f"- **{label}:** {claim}{suffix}"
        if explanation:
            line += f" — {explanation}"
        if study_details:
            line += f" Study/context: {study_details}"
        if limitations:
            line += " Limitations: " + "; ".join(limitations)
        if qualification:
            line += f" Qualification: {qualification}"
        if include_claim_ids:
            line += _render_source_comment(item.source_claim_ids)
        scientific_lines.append(line)
    if scientific_lines:
        sections.append(("Scientific Claims and Statistics", scientific_lines))

    takeaway_lines = [
        f"- {item}"
        for item in _unique_items(list(getattr(document, "actionable_takeaways", [])))
    ]
    if takeaway_lines:
        sections.append(("Actionable Takeaways", takeaway_lines))

    quote_lines: list[str] = []
    seen_quotes: set[str] = set()
    for quote in getattr(document, "important_quotes", []):
        text = " ".join(str(quote.text).split()).strip()
        if not text:
            continue
        key = text.lower()
        if key in seen_quotes:
            continue
        seen_quotes.add(key)
        speaker = " ".join(str(quote.speaker).split()).strip() if quote.speaker else "Speaker"
        timestamp = (
            f"{float(quote.timestamp):.2f}s"
            if quote.timestamp is not None
            else "unknown"
        )
        line = f'- "{text}" — {speaker} (timestamp {timestamp})'
        if include_claim_ids:
            line += _render_source_comment(quote.source_claim_ids)
        quote_lines.append(line)
    if quote_lines:
        sections.append(("Important Quotes", quote_lines))

    resource_lines: list[str] = []
    seen_resources: set[str] = set()
    for item in getattr(document, "people_and_resources", []):
        name = " ".join(str(item.name).split()).strip()
        if not name:
            continue
        key = (name.lower(), str(item.type).lower())
        if key in seen_resources:
            continue
        seen_resources.add(key)
        res_type = " ".join(str(item.type).split()).strip()
        context = " ".join(str(item.context).split()).strip()
        line = f"- **{name}**"
        if res_type:
            line += f" ({res_type})"
        if context:
            line += f": {context}"
        resource_lines.append(line)
    if resource_lines:
        sections.append(("People and Resources Mentioned", resource_lines))

    if has_ocr:
        visual_lines = [
            f"- {item}"
            for item in _unique_items(
                list(getattr(document, "additional_visual_information", []))
            )
        ]
        if visual_lines:
            sections.append(("Additional Visual Information", visual_lines))

    final_lines = [
        f"- {item}"
        for item in _unique_items(list(getattr(document, "final_takeaways", [])))
    ]
    if final_lines:
        sections.append(("Final Takeaways", final_lines))

    parts = [f"# {title}"]
    for heading, body in sections:
        parts.append(f"## {heading}")
        parts.append("\n".join(body))

    return ("\n\n".join(parts).strip() + "\n")
