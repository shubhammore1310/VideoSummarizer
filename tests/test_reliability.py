from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import SAMPLE_TRANSCRIPT, VALID_FINAL_MARKDOWN, FakeSummarizer
from consolidation import consolidate_extractions
from coverage import build_coverage_target
from extraction import EXTRACTION_SYSTEM_PROMPT
from schemas import (
    ChunkExtraction,
    ConsolidatedKnowledge,
    FinalDocument,
    Recommendation,
    Topic,
)
from summarizer import (
    COVERAGE_REPAIR_PROMPT,
    HuggingFaceSummarizer,
    LLMResponse,
    PermanentOnlineError,
)


class Http400(Exception):
    status_code = 400


def make_hf(monkeypatch=None, **kwargs):
    defaults = dict(
        model="online/model",
        local_model="local/model",
        token="fake-token",
        prefer_online=True,
        chunk_max_tokens=50,
        chunk_overlap_tokens=5,
        extraction_max_tokens=256,
        final_max_tokens=256,
        consolidation_max_tokens=256,
        model_context_tokens=4096,
    )
    defaults.update(kwargs)
    return HuggingFaceSummarizer(**defaults)


def test_unsupported_hf_model_cached_and_falls_back_once(monkeypatch):
    calls = {"online": 0, "local": 0}

    class FakeClient:
        def chat_completion(self, **kwargs):
            calls["online"] += 1
            raise Http400(
                "Bad request: {'code': 'model_not_supported', "
                "'message': \"The requested model is not supported by any provider\"}"
            )

    summarizer = make_hf()
    summarizer._online_checked = True
    summarizer._use_online = True
    summarizer._online_client = FakeClient()
    summarizer._online_clients["online/model"] = summarizer._online_client
    summarizer._reset_metrics()

    def fake_local(system, user, max_tokens):
        calls["local"] += 1
        return LLMResponse(content="local answer", input_tokens=2, output_tokens=2)

    monkeypatch.setattr(summarizer, "_chat_local", fake_local)

    first = summarizer._chat_with_meta("system", "user", 64)
    second = summarizer._chat_with_meta("system", "user", 64)
    assert first.content == "local answer"
    assert second.content == "local answer"
    assert calls["online"] == 1
    assert calls["local"] == 2
    assert summarizer.provider == "huggingface-local"
    assert ("online/model", "auto") in summarizer._online_unsupported
    assert "model_not_supported" in summarizer.metrics["online_fallback_reason"]
    assert summarizer._local_model_name() == "local/model"


def test_known_unsupported_combination_skips_online_without_request(monkeypatch):
    calls = {"online": 0}

    class FakeClient:
        def chat_completion(self, **kwargs):
            calls["online"] += 1
            raise Http400("model_not_supported: not supported by any provider")

    summarizer = make_hf()
    summarizer._online_client = FakeClient()
    summarizer._online_clients["online/model"] = summarizer._online_client

    with pytest.raises(PermanentOnlineError):
        summarizer._chat_online("system", "user", 64)
    with pytest.raises(PermanentOnlineError):
        summarizer._chat_online("system", "user", 64)

    assert calls["online"] == 1
    assert ("online/model", "auto") in summarizer._online_unsupported


def test_permanent_http_400_is_not_retried():
    calls = {"online": 0}

    class FakeClient:
        def chat_completion(self, **kwargs):
            calls["online"] += 1
            raise Http400("Bad request: invalid request parameter")

    summarizer = make_hf()
    summarizer._online_client = FakeClient()
    summarizer._online_clients["online/model"] = summarizer._online_client

    with pytest.raises(PermanentOnlineError):
        summarizer._chat_online("system", "user", 64)
    assert calls["online"] == 1


def test_recommendation_schema_accepts_string_dict_and_mixed_formats():
    string_rec = Recommendation.model_validate("Take a daily walk.")
    assert string_rec.text == "Take a daily walk."
    assert string_rec.recommendation_type == "general"

    dict_rec = Recommendation.model_validate(
        {
            "text": "Use a timer.",
            "recommendation_type": "method",
            "evidence": "Use a timer.",
        }
    )
    assert dict_rec.recommendation_type == "method"

    topic = Topic(
        name="Focus",
        recommendations=[
            "Take a break.",
            {"text": "Use a timer.", "recommendation_type": "method"},
        ],
    )
    assert len(topic.recommendations) == 2
    assert topic.recommendations[0].text == "Take a break."
    assert topic.recommendations[1].recommendation_type == "method"


def test_extraction_and_consolidation_preserve_recommendation_types():
    from chunking import TranscriptChunk
    from extraction import extract_chunk

    chunk = TranscriptChunk(
        chunk_id=1,
        start_time=0.0,
        end_time=5.0,
        text="[0.00 --> 5.00] Use a timer.",
    )
    payload = {
        "chunk_id": 1,
        "start_time": 0.0,
        "end_time": 5.0,
        "topics": [
            {
                "name": "Focus",
                "explanation": "Focus methods.",
                "claims": [],
                "examples": [],
                "methods": [],
                "recommendations": [
                    {"text": "Use a timer.", "recommendation_type": "method"},
                    "Take a short break.",
                ],
                "limitations": [],
            }
        ],
        "quotes": [],
        "people": [],
        "resources": [],
        "urls": [],
    }
    extraction = extract_chunk(
        lambda system, user, max_tokens: json.dumps(payload),
        chunk,
        retries=0,
    )
    assert extraction.topics[0].recommendations[0].recommendation_type == "method"
    assert extraction.topics[0].recommendations[1].text == "Take a short break."

    extraction2 = ChunkExtraction(
        chunk_id=2,
        topics=[
            Topic(
                name="Focus",
                recommendations=[
                    {"text": "Use a timer.", "recommendation_type": "method"},
                    "Avoid distractions.",
                ],
            )
        ],
    )
    knowledge, _ = consolidate_extractions([extraction, extraction2])
    recs = knowledge.topics[0].recommendations
    timer_recs = [rec for rec in recs if rec.text == "Use a timer."]
    assert len(timer_recs) == 1
    assert timer_recs[0].recommendation_type == "method"
    assert any(rec.text == "Avoid distractions." for rec in recs)
    assert all(rec.text for rec in recs)

    target = build_coverage_target(knowledge)
    assert any(
        item["text"] == "Use a timer." and item.get("recommendation_type") == "method"
        for item in target["recommendations"]
    )


def test_markdown_generation_accepts_recommendation_dicts():
    doc = FinalDocument(
        title="Focus",
        executive_summary="Summary.",
        actionable_takeaways=[
            {"text": "Use a timer.", "recommendation_type": "method"},
            "Take a break.",
        ],
        final_takeaways=["Remember focus."],
    )
    assert "Use a timer. (Type: method)" in doc.actionable_takeaways
    from markdown import render_final_document

    rendered = render_final_document(doc)
    assert "Use a timer. (Type: method)" in rendered
    assert "Take a break." in rendered


class RepairFailureSummarizer(FakeSummarizer):
    def __init__(self, extraction_payload, initial_document, **kwargs):
        super().__init__(**kwargs)
        self.extraction_payload = extraction_payload
        self.initial_document = initial_document
        self.repair_calls = 0

    def _chat_with_meta(self, system, user, max_tokens=None):
        self.calls.append({"system": system, "user": user, "max_tokens": max_tokens})
        if system == EXTRACTION_SYSTEM_PROMPT:
            return LLMResponse(
                content=json.dumps(self.extraction_payload),
                input_tokens=10,
                output_tokens=10,
                duration_s=0.01,
            )
        if system == COVERAGE_REPAIR_PROMPT:
            self.repair_calls += 1
            return LLMResponse(
                content="{}",
                input_tokens=5,
                output_tokens=2,
                duration_s=0.01,
            )
        return LLMResponse(
            content=json.dumps(self.initial_document),
            input_tokens=10,
            output_tokens=10,
            duration_s=0.01,
        )


def _repair_payload(extra_topic=None):
    topics = [
        {
            "name": "Sleep",
            "explanation": "Sleep supports memory.",
            "claims": [
                {
                    "text": "Sleep improves memory.",
                    "evidence": "Sleep improves memory.",
                    "timestamp": 1.0,
                    "attribution": "speaker",
                    "claim_type": "fact",
                }
            ],
            "examples": [],
            "methods": [],
            "recommendations": [],
            "limitations": [],
        },
        {
            "name": "Exercise",
            "explanation": "Exercise supports mood.",
            "claims": [
                {
                    "text": "Exercise reduces anxiety.",
                    "evidence": "Exercise reduces anxiety.",
                    "timestamp": 6.0,
                    "attribution": "speaker",
                    "claim_type": "fact",
                }
            ],
            "examples": [],
            "methods": [],
            "recommendations": [
                {
                    "text": "Take a daily walk.",
                    "recommendation_type": "habit",
                    "evidence": "Take a daily walk.",
                }
            ],
            "limitations": [],
        },
    ]
    if extra_topic:
        topics.append(extra_topic)
    return {
        "chunk_id": 1,
        "start_time": 0.0,
        "end_time": 15.0,
        "topics": topics,
        "quotes": [],
        "people": [],
        "resources": [],
        "urls": [],
    }


def _initial_sleep_document():
    return {
        "title": "Sleep and Exercise",
        "executive_summary": "Sleep and exercise support health.",
        "key_insights": [
            {
                "title": "Sleep",
                "explanation": "Sleep improves memory.",
                "source_claim_ids": ["claim_001"],
            }
        ],
        "detailed_notes": [
            {
                "topic": "Sleep",
                "content": "Sleep improves memory.",
                "source_claim_ids": ["claim_001"],
            }
        ],
        "final_takeaways": ["Sleep matters."],
    }


def test_coverage_repair_failure_injects_source_supported_claims_and_recommendations(tmp_path):
    transcript = (
        "[0.00 --> 5.00] Sleep improves memory.\n"
        "[5.00 --> 10.00] Exercise reduces anxiety.\n"
        "[10.00 --> 12.00] Take a daily walk.\n"
    )
    summarizer = RepairFailureSummarizer(
        _repair_payload(),
        _initial_sleep_document(),
        chunk_max_tokens=200,
        chunk_overlap_tokens=10,
        extraction_retries=0,
        final_structured_retries=0,
        coverage_repair_attempts=1,
    )
    result = summarizer.summarize(transcript, output_dir=tmp_path, stem="fallback")
    assert summarizer.repair_calls == 1
    assert result.metrics["coverage_fallback_injected"] is True
    assert result.metrics["coverage_fallback_added_claims"] >= 1
    assert result.metrics["coverage_fallback_added_recommendations"] >= 1
    assert "Source-supported detail" in result.markdown
    assert "Exercise reduces anxiety." in result.markdown
    assert "Take a daily walk." in result.markdown
    assert "Source-supported recommendation" in result.markdown
    assert "claim_002" not in result.markdown
    coverage = json.loads(result.coverage_path.read_text(encoding="utf-8"))
    assert coverage["summary"]["coverage_ok"] is True
    assert coverage["summary"]["important_claims_missing"] == 0
    assert coverage["summary"]["recommendations_missing"] == 0
    assert result.validation_report["quality_gates"]["coverage_repair_attempted_when_needed"] is True
    provenance = json.loads(result.provenance_path.read_text(encoding="utf-8"))
    assert any(item["claim_id"] == "claim_002" for item in provenance["claims"])


def test_coverage_fallback_never_adds_unsupported_claim_and_preserves_warnings(tmp_path):
    transcript = (
        "[0.00 --> 5.00] Sleep improves memory.\n"
        "[5.00 --> 10.00] Exercise reduces anxiety.\n"
    )
    unsupported_topic = {
        "name": "Unsupported",
        "explanation": "Unsupported claim.",
        "claims": [
            {
                "text": "Unsupported claim about magic.",
                "evidence": "This evidence is not in the transcript.",
                "timestamp": 12.0,
                "attribution": "speaker",
                "claim_type": "fact",
            }
        ],
        "examples": [],
        "methods": [],
        "recommendations": [],
        "limitations": [],
    }
    summarizer = RepairFailureSummarizer(
        _repair_payload(unsupported_topic),
        _initial_sleep_document(),
        chunk_max_tokens=200,
        chunk_overlap_tokens=10,
        extraction_retries=0,
        final_structured_retries=0,
        coverage_repair_attempts=0,
    )
    result = summarizer.summarize(transcript, output_dir=tmp_path, stem="unsupported")
    assert "Unsupported claim about magic." not in result.markdown
    assert result.metrics["coverage_fallback_injected"] is True
    assert result.metrics["important_claims_retained"] == 2
    assert result.metrics["important_claims_total"] == 3
    assert result.metrics["missing_important_claims"] == 1
    assert any("Coverage gaps remain" in warning for warning in result.warnings)
    assert any("Unresolved final quality gate" in warning for warning in result.warnings)
    gates = result.validation_report["quality_gates"]
    assert gates["important_claims_represented"] is False
    assert gates["coverage_repair_attempted_when_needed"] is True


def test_detailed_depth_prompt_prioritizes_coverage(tmp_path):
    summarizer = FakeSummarizer(
        final_markdown=VALID_FINAL_MARKDOWN,
        summary_depth="detailed",
        extraction_retries=0,
        final_structured_retries=0,
    )
    summarizer.summarize(SAMPLE_TRANSCRIPT, output_dir=tmp_path, stem="depth")
    final_users = [
        call["user"]
        for call in summarizer.calls
        if call["system"] == summarizer.prompt
    ]
    assert final_users
    assert "Depth setting: detailed" in final_users[0]
    assert "Prioritize information coverage over extreme brevity" in final_users[0]
    assert "expand substantially beyond Key Insights" in final_users[0]
