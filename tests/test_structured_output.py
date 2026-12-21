from __future__ import annotations

import json

from conftest import (
    SAMPLE_TRANSCRIPT,
    VALID_FINAL_MARKDOWN,
    FakeSummarizer,
)
from extraction import EXTRACTION_SYSTEM_PROMPT
from markdown import render_final_document, validate_markdown
from schemas import FinalDocument
from summarizer import LLMResponse, SHRINK_PROMPT


def final_document_dict(title="Test Video", quote=None):
    return {
        "title": title,
        "executive_summary": "This video explains task switching and productivity.",
        "key_insights": [
            {
                "title": "Task switching cost",
                "explanation": "Switching attention reduces productivity.",
                "source_claim_ids": ["claim_001"],
            }
        ],
        "detailed_notes": [
            {
                "topic": "Task switching",
                "content": "The speaker explains that switching attention loses up to 60% of productivity.",
                "source_claim_ids": ["claim_001"],
            }
        ],
        "scientific_claims": [
            {
                "claim": "People lose up to 60% of productivity when switching attention.",
                "explanation": "Attributed to the speaker.",
                "timestamp": 4.0,
                "evidence": "Every time you switch attention you lose up to 60% of productivity.",
                "source_claim_ids": ["claim_001"],
            }
        ],
        "actionable_takeaways": ["Separate planning time from execution time."],
        "important_quotes": (
            [quote]
            if quote is not None
            else [
                {
                    "text": "Every time you switch attention you lose up to 60% of productivity.",
                    "speaker": "Speaker",
                    "timestamp": 4.0,
                    "source_claim_ids": ["claim_001"],
                }
            ]
        ),
        "people_and_resources": [],
        "additional_visual_information": [],
        "final_takeaways": ["Plan decisions before execution."],
    }


class FinalSequenceSummarizer(FakeSummarizer):
    def __init__(self, final_responses, truncated_flags=None, **kwargs):
        super().__init__(**kwargs)
        self.final_responses = list(final_responses)
        self.truncated_flags = list(truncated_flags or [False] * len(final_responses))
        self.final_calls = 0

    def _chat_with_meta(self, system, user, max_tokens=None):
        if system in {EXTRACTION_SYSTEM_PROMPT, SHRINK_PROMPT}:
            return super()._chat_with_meta(system, user, max_tokens)

        self.calls.append({"system": system, "user": user, "max_tokens": max_tokens})
        self.final_calls += 1
        content = self.final_responses.pop(0)
        truncated = self.truncated_flags.pop(0)
        return LLMResponse(
            content=content,
            truncated=truncated,
            input_tokens=10,
            output_tokens=10,
            duration_s=0.01,
        )


def test_deterministic_renderer_sections_and_empty_omission():
    doc = FinalDocument.model_validate(final_document_dict())
    first = render_final_document(doc)
    second = render_final_document(doc)
    assert first == second
    for heading in [
        "## Executive Summary",
        "## Key Insights",
        "## Detailed Notes",
        "## Scientific Claims and Statistics",
        "## Actionable Takeaways",
        "## Important Quotes",
        "## Final Takeaways",
    ]:
        assert first.count(heading) == 1
    assert "## People and Resources Mentioned" not in first
    assert "## Additional Visual Information" not in first
    validation = validate_markdown(first)
    assert not validation.duplicate_headings
    assert not validation.empty_sections


def test_renderer_merges_duplicate_topics():
    data = final_document_dict()
    data["detailed_notes"] = [
        {"topic": "Focus", "content": "First detail.", "source_claim_ids": ["claim_001"]},
        {"topic": "Focus", "content": "Second detail.", "source_claim_ids": ["claim_002"]},
    ]
    doc = FinalDocument.model_validate(data)
    rendered = render_final_document(doc)
    assert rendered.count("### Focus") == 1
    assert "First detail." in rendered
    assert "Second detail." in rendered


def test_structured_final_document_success(tmp_path):
    summarizer = FinalSequenceSummarizer(
        [json.dumps(final_document_dict())],
        extraction_retries=0,
        final_structured_retries=1,
    )
    result = summarizer.summarize(
        SAMPLE_TRANSCRIPT,
        output_dir=tmp_path,
        stem="structured",
    )
    assert result.metrics["final_format"] == "structured_json"
    assert result.structured_document is not None
    assert result.output_path.read_text(encoding="utf-8").startswith("# Test Video")
    assert "## Executive Summary" in result.markdown
    assert "Every time you switch attention you lose up to 60% of productivity." in result.markdown
    validation = validate_markdown(result.markdown)
    assert not validation.duplicate_headings
    assert not validation.empty_sections


def test_invalid_structured_json_retries_with_corrective_prompt(tmp_path):
    summarizer = FinalSequenceSummarizer(
        [
            "this is not json",
            json.dumps(final_document_dict(title="Corrected Title")),
        ],
        extraction_retries=0,
        final_structured_retries=1,
    )
    result = summarizer.summarize(
        SAMPLE_TRANSCRIPT,
        output_dir=tmp_path,
        stem="retry",
    )
    assert summarizer.final_calls == 2
    assert result.metrics["final_format"] == "structured_json"
    assert result.metrics["final_structured_retries"] == 1
    assert result.output_path.read_text(encoding="utf-8").startswith("# Corrected Title")


def test_missing_structured_fields_retried(tmp_path):
    summarizer = FinalSequenceSummarizer(
        [
            json.dumps({"title": "Incomplete"}),
            json.dumps(final_document_dict(title="Complete Title")),
        ],
        extraction_retries=0,
        final_structured_retries=1,
    )
    result = summarizer.summarize(
        SAMPLE_TRANSCRIPT,
        output_dir=tmp_path,
        stem="missing",
    )
    assert summarizer.final_calls == 2
    assert result.output_path.read_text(encoding="utf-8").startswith("# Complete Title")


def test_invalid_structured_json_falls_back_to_markdown_with_warning(tmp_path):
    summarizer = FinalSequenceSummarizer(
        [VALID_FINAL_MARKDOWN, VALID_FINAL_MARKDOWN],
        extraction_retries=0,
        final_structured_retries=1,
    )
    result = summarizer.summarize(
        SAMPLE_TRANSCRIPT,
        output_dir=tmp_path,
        stem="fallback",
    )
    assert result.metrics["final_format"] == "markdown"
    assert result.metrics["final_structured_fallbacks"] == 1
    assert result.output_path.read_text(encoding="utf-8").startswith("# Test Video")


def test_truncated_structured_response_triggers_bounded_regeneration(tmp_path):
    summarizer = FinalSequenceSummarizer(
        [
            json.dumps(final_document_dict(title="First Truncated")),
            json.dumps(final_document_dict(title="Regenerated Complete")),
        ],
        truncated_flags=[True, False],
        extraction_retries=0,
        final_structured_retries=0,
    )
    result = summarizer.summarize(
        SAMPLE_TRANSCRIPT,
        output_dir=tmp_path,
        stem="regen",
    )
    assert summarizer.final_calls == 2
    assert result.metrics["regeneration_attempts"] == 1
    assert result.output_path.read_text(encoding="utf-8").startswith("# Regenerated Complete")


def test_unverified_quotes_in_structured_document_are_removed(tmp_path):
    data = final_document_dict(
        quote={
            "text": "This quotation is not in the transcript.",
            "speaker": "Speaker",
            "timestamp": 4.0,
            "source_claim_ids": ["claim_001"],
        }
    )
    summarizer = FinalSequenceSummarizer(
        [json.dumps(data)],
        extraction_retries=0,
        final_structured_retries=0,
    )
    result = summarizer.summarize(
        SAMPLE_TRANSCRIPT,
        output_dir=tmp_path,
        stem="quotes",
    )
    assert "not in the transcript" not in result.markdown
    assert any("unverified quotation" in warning.lower() for warning in result.warnings)


def test_final_document_schema_coerces_scalar_list_fields():
    data = final_document_dict()
    data["final_takeaways"] = "Understand decision fatigue and manage it."
    data["actionable_takeaways"] = "Plan decisions in advance."
    data["key_insights"] = "Task switching has a measurable cost."
    doc = FinalDocument.model_validate(data)
    assert doc.final_takeaways == ["Understand decision fatigue and manage it."]
    assert doc.actionable_takeaways == ["Plan decisions in advance."]
    assert doc.key_insights[0].explanation == "Task switching has a measurable cost."


def test_scalar_final_takeaways_success_without_retry(tmp_path):
    data = final_document_dict()
    data["final_takeaways"] = "Plan decisions before execution to reduce decision fatigue."
    summarizer = FinalSequenceSummarizer(
        [json.dumps(data)],
        extraction_retries=0,
        final_structured_retries=1,
    )
    result = summarizer.summarize(
        SAMPLE_TRANSCRIPT,
        output_dir=tmp_path,
        stem="scalar",
    )
    assert summarizer.final_calls == 1
    assert result.metrics["final_format"] == "structured_json"
    assert "Plan decisions before execution to reduce decision fatigue." in result.markdown


def test_non_json_response_after_retries_uses_legacy_markdown_fallback(tmp_path):
    summarizer = FinalSequenceSummarizer(
        [
            "not valid json",
            "still not valid json",
            VALID_FINAL_MARKDOWN,
        ],
        extraction_retries=0,
        final_structured_retries=1,
    )
    result = summarizer.summarize(
        SAMPLE_TRANSCRIPT,
        output_dir=tmp_path,
        stem="legacy-fallback",
    )
    assert summarizer.final_calls == 3
    assert result.metrics["final_format"] == "markdown"
    assert result.metrics["final_structured_fallbacks"] == 1
    assert result.output_path.read_text(encoding="utf-8").startswith("# Test Video")
