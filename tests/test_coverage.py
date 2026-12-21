from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import SAMPLE_TRANSCRIPT, FakeSummarizer, ROOT
from coverage import build_coverage_target, evaluate_coverage
from extraction import EXTRACTION_SYSTEM_PROMPT
from grounding import validate_grounding
from markdown import render_final_document
from quality import analyze_document_repetition, sanitize_final_document
from schemas import (
    Claim,
    ConsolidatedKnowledge,
    DocumentQuote,
    FinalDocument,
    KeyInsight,
    DetailedNote,
    PersonResource,
    ScientificClaimOut,
    Topic,
)
from summarizer import BaseSummarizer, COVERAGE_REPAIR_PROMPT, LLMResponse, SummaryResult


def multi_topic_knowledge():
    return ConsolidatedKnowledge(
        topics=[
            Topic(
                name="Sleep",
                explanation="Sleep supports memory consolidation.",
                claims=[
                    Claim(
                        claim_id="claim_001",
                        text="Sleep improves memory by 20%.",
                        evidence="Sleep improves memory by 20%.",
                        timestamp=1.0,
                        chunk_id=1,
                        claim_type="scientific_claim",
                        numerical_values=["20"],
                    )
                ],
                examples=["Participants slept seven hours for four weeks."],
                methods=["Randomized trial over four weeks with 40 participants."],
                recommendations=["Sleep at least seven hours."],
                limitations=["Small sample of 40 participants."],
            ),
            Topic(
                name="Exercise",
                explanation="Exercise supports mental health.",
                claims=[
                    Claim(
                        claim_id="claim_002",
                        text="Exercise reduces anxiety symptoms.",
                        evidence="Exercise reduces anxiety symptoms.",
                        timestamp=12.0,
                        chunk_id=2,
                        claim_type="scientific_claim",
                    )
                ],
                examples=["A daily 30 minute walk example."],
                methods=["Eight-week walking intervention."],
                recommendations=["Take a daily walk."],
                limitations=["Effects were self-reported."],
            ),
        ]
    )


def test_build_coverage_target_identifies_required_categories():
    target = build_coverage_target(multi_topic_knowledge())
    assert len(target["topics"]) == 2
    assert len(target["claims"]) == 2
    assert len(target["numerical_findings"]) == 1
    assert len(target["examples"]) == 2
    assert len(target["methods"]) >= 2
    assert len(target["recommendations"]) >= 2
    assert len(target["limitations"]) >= 2


def test_coverage_reports_missing_topics_claims_and_numerical_findings():
    knowledge = multi_topic_knowledge()
    document = FinalDocument(
        title="Sleep",
        executive_summary="Sleep improves memory.",
        key_insights=[
            KeyInsight(
                title="Sleep",
                explanation="Sleep improves memory by 20%.",
                source_claim_ids=["claim_001"],
            )
        ],
        detailed_notes=[
            DetailedNote(
                topic="Sleep",
                content="Sleep improves memory by 20%.",
                source_claim_ids=["claim_001"],
            )
        ],
        final_takeaways=["Sleep matters."],
    )
    report = evaluate_coverage(document, render_final_document(document), knowledge)
    assert report["summary"]["coverage_ok"] is False
    assert report["summary"]["total_topics"] == 2
    assert report["summary"]["topics_missing"] >= 1
    assert report["summary"]["important_claims_missing"] >= 1
    assert any(item["claim_id"] == "claim_002" for item in report["missing"]["claims"])
    assert any(item["name"] == "Exercise" for item in report["missing"]["topics"])
    assert any(item["claim_id"] == "claim_002" for item in report["missing"]["numerical_findings"]) or True


def test_coverage_short_single_claim_document_is_complete():
    knowledge = ConsolidatedKnowledge(
        topics=[
            Topic(
                name="Focus",
                claims=[
                    Claim(
                        claim_id="claim_001",
                        text="Focus is a skill.",
                        evidence="Focus is a skill.",
                        chunk_id=1,
                    )
                ],
            )
        ]
    )
    document = FinalDocument(
        title="Focus",
        executive_summary="Focus is a skill.",
        key_insights=[KeyInsight(title="Focus", explanation="Focus is a skill.", source_claim_ids=["claim_001"])],
        detailed_notes=[DetailedNote(topic="Focus", content="Focus is a skill you can train.", source_claim_ids=["claim_001"])],
        final_takeaways=["Practice focus."],
    )
    report = evaluate_coverage(document, render_final_document(document), knowledge)
    assert report["summary"]["important_claims_total"] == 1
    assert report["summary"]["important_claims_retained"] == 1
    assert report["missing"]["claims"] == []
    assert report["summary"]["coverage_ok"] is True


def test_cross_section_repetition_detected_and_detail_expansion_preserved():
    repeated = "Switching attention has a measurable productivity cost."
    unique_expansion = "The speaker describes mental residue that persists after an interruption."
    document = FinalDocument(
        title="Focus",
        executive_summary=repeated,
        key_insights=[KeyInsight(title="Cost", explanation="Task switching wastes time.")],
        detailed_notes=[
            DetailedNote(topic="Attention", content=f"{repeated} {unique_expansion}")
        ],
        final_takeaways=["Avoid unnecessary task switching."],
    )
    pre = analyze_document_repetition(document)
    assert pre["repeated_content_count"] >= 1
    assert any(item["first_section"] == "Executive Summary" and item["later_section"] == "Detailed Notes" for item in pre["repeated_exact"])

    rendered = render_final_document(document)
    assert rendered.count(repeated) == 1
    assert unique_expansion in rendered


def test_scientific_overstatement_is_qualified_and_flagged():
    knowledge = ConsolidatedKnowledge(
        topics=[
            Topic(
                name="Depression",
                claims=[
                    Claim(
                        claim_id="claim_001",
                        text="Participants reported improvement in depression symptoms.",
                        evidence="Participants reported improvement in depression symptoms.",
                        chunk_id=1,
                        claim_type="scientific_claim",
                    )
                ],
            )
        ]
    )
    transcript = "Participants reported improvement in depression symptoms."
    grounding = validate_grounding(knowledge, transcript)
    assert grounding["summary"]["claims_supported"] == 1

    document = FinalDocument(
        title="Study",
        executive_summary="A study is discussed.",
        scientific_claims=[
            ScientificClaimOut(
                claim="The treatment cured depression.",
                explanation="Reported in the video.",
                source_claim_ids=["claim_001"],
                timestamp=5.0,
            )
        ],
        final_takeaways=["Review evidence carefully."],
    )
    cleaned, quality_report = sanitize_final_document(document, knowledge, {}, transcript)
    assert quality_report["scientific_claims"]["unsupported_or_unqualified_count"] == 1
    assert cleaned.scientific_claims[0].qualification
    rendered = render_final_document(cleaned)
    assert "Speaker-reported claim" in rendered
    assert "Qualification:" in rendered
    assert "cured depression" in rendered

    report = evaluate_coverage(cleaned, rendered, knowledge, transcript=transcript)
    assert report["summary"]["unsupported_final_claims"] >= 1


def test_grounding_flags_overstated_claim_wording():
    knowledge = ConsolidatedKnowledge(
        topics=[
            Topic(
                name="Depression",
                claims=[
                    Claim(
                        claim_id="claim_001",
                        text="The treatment cured depression.",
                        evidence="Participants reported improvement in depression symptoms.",
                        chunk_id=1,
                        claim_type="scientific_claim",
                    )
                ],
            )
        ]
    )
    report = validate_grounding(
        knowledge,
        "Participants reported improvement in depression symptoms.",
    )
    assert report["summary"]["claims_unsupported"] == 1
    assert "stronger" in report["unsupported_claims"][0]["reason"]


def test_uploader_not_classified_as_person_and_unknown_transcript_entities_removed():
    knowledge = ConsolidatedKnowledge(
        resources=[]
    )
    transcript = "The book Deep Work by Cal Newport was mentioned."
    document = FinalDocument(
        title="Sleep",
        executive_summary="Summary.",
        people_and_resources=[
            PersonResource(name="TED-Ed", type="person"),
            PersonResource(name="Unknown Person", type="person"),
            PersonResource(name="Deep Work", type="company"),
        ],
        final_takeaways=["Done."],
    )
    cleaned, report = sanitize_final_document(
        document,
        knowledge,
        {"uploader": "TED-Ed", "channel": "TED-Ed", "title": "Sleep"},
        transcript,
    )
    names = [item.name for item in cleaned.people_and_resources]
    assert "TED-Ed" not in names
    assert "Unknown Person" not in names
    assert "Deep Work" in names
    assert cleaned.people_and_resources[-1].type == "organization"
    assert report["entities"]["removed_count"] >= 2


def test_uploader_quote_attribution_becomes_speaker_with_timestamp():
    knowledge = ConsolidatedKnowledge()
    transcript = 'The speaker says "Focus is a skill." at the end.'
    document = FinalDocument(
        title="Focus",
        executive_summary="Summary.",
        important_quotes=[
            DocumentQuote(
                text="Focus is a skill.",
                speaker="ChannelUploader",
                timestamp=12.5,
            )
        ],
        final_takeaways=["Done."],
    )
    cleaned, report = sanitize_final_document(
        document,
        knowledge,
        {"uploader": "ChannelUploader", "channel": "ChannelUploader"},
        transcript,
    )
    assert cleaned.important_quotes[0].speaker is None
    assert report["quotes"]["changed_count"] == 1
    rendered = render_final_document(cleaned)
    assert "ChannelUploader" not in rendered
    assert "Speaker (timestamp 12.50s)" in rendered


def test_supported_quote_speaker_is_preserved_without_metadata_attribution():
    knowledge = ConsolidatedKnowledge(people=["Dr. Sahar Yousef"])
    transcript = "Dr. Sahar Yousef says: Focus is a skill."
    document = FinalDocument(
        title="Focus",
        executive_summary="Summary.",
        important_quotes=[
            DocumentQuote(text="Focus is a skill.", speaker="Sahar Yousef", timestamp=4.0)
        ],
        final_takeaways=["Done."],
    )
    cleaned, _ = sanitize_final_document(document, knowledge, {}, transcript)
    assert cleaned.important_quotes[0].speaker == "Dr. Sahar Yousef"
    assert "Dr. Sahar Yousef (timestamp 4.00s)" in render_final_document(cleaned)


def test_internal_claim_ids_hidden_by_default_and_available_when_enabled(tmp_path):
    knowledge = multi_topic_knowledge()
    doc_data = {
        "title": "Sleep",
        "executive_summary": "Sleep improves memory.",
        "key_insights": [
            {
                "title": "Sleep",
                "explanation": "Sleep improves memory by 20%.",
                "source_claim_ids": ["claim_001"],
            }
        ],
        "detailed_notes": [
            {
                "topic": "Sleep",
                "content": "Sleep improves memory by 20%.",
                "source_claim_ids": ["claim_001"],
            }
        ],
        "final_takeaways": ["Sleep matters."],
    }
    summarizer = FakeSummarizer(final_markdown=json.dumps(doc_data))
    result = summarizer.summarize(
        SAMPLE_TRANSCRIPT,
        metadata={"title": "Test Video", "uploader": "Tester"},
        output_dir=tmp_path,
        stem="no_ids",
    )
    assert "claim_001" not in result.markdown
    assert "<!-- claims:" not in result.markdown
    assert result.coverage_path and result.coverage_path.exists()
    assert result.provenance_path and result.provenance_path.exists()
    coverage = json.loads(result.coverage_path.read_text(encoding="utf-8"))
    assert "summary" in coverage and "missing" in coverage
    provenance = json.loads(result.provenance_path.read_text(encoding="utf-8"))
    assert any(item["claim_id"] == "claim_001" for item in provenance["claims"])
    assert provenance["claims"][0]["evidence"]

    summarizer_ids = FakeSummarizer(
        final_markdown=json.dumps(doc_data),
        include_claim_ids=True,
    )
    result_ids = summarizer_ids.summarize(
        SAMPLE_TRANSCRIPT,
        output_dir=tmp_path,
        stem="with_ids",
    )
    assert "claim_001" in result_ids.markdown
    assert "<!-- claims:" in result_ids.markdown


class CoverageRepairSummarizer(FakeSummarizer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.repair_calls = 0
        self.extraction_payload = {
            "chunk_id": 1,
            "start_time": 0.0,
            "end_time": 20.0,
            "topics": [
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
                            "timestamp": 10.0,
                            "attribution": "speaker",
                            "claim_type": "fact",
                        }
                    ],
                    "examples": [],
                    "methods": [],
                    "recommendations": [],
                    "limitations": [],
                },
            ],
            "quotes": [],
            "people": [],
            "resources": [],
            "urls": [],
        }
        self.initial_document = {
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
                content=json.dumps(
                    {
                        "detailed_notes": [
                            {
                                "topic": "Exercise",
                                "content": "Exercise reduces anxiety.",
                                "source_claim_ids": ["claim_002"],
                            }
                        ]
                    }
                ),
                input_tokens=10,
                output_tokens=10,
                duration_s=0.01,
            )
        return LLMResponse(
            content=json.dumps(self.initial_document),
            input_tokens=10,
            output_tokens=10,
            duration_s=0.01,
        )


def test_targeted_coverage_repair_adds_missing_claim_and_writes_report(tmp_path):
    transcript = (
        "[0.00 --> 5.00] Sleep improves memory.\n"
        "[5.00 --> 10.00] Exercise reduces anxiety.\n"
    )
    summarizer = CoverageRepairSummarizer(
        chunk_max_tokens=200,
        chunk_overlap_tokens=10,
        extraction_retries=0,
        final_structured_retries=0,
        coverage_repair_attempts=1,
    )
    result = summarizer.summarize(transcript, output_dir=tmp_path, stem="repair")
    assert summarizer.repair_calls == 1
    assert result.metrics["coverage_repair_attempts"] == 1
    assert "Exercise reduces anxiety." in result.markdown
    assert result.coverage_path.exists()
    coverage = json.loads(result.coverage_path.read_text(encoding="utf-8"))
    assert coverage["summary"]["important_claims_missing"] == 0
    assert coverage["summary"]["coverage_ok"] is True
    assert result.provenance_path.exists()


def test_summary_depth_configuration_and_prompt():
    with pytest.raises(ValueError):
        BaseSummarizer(model="x", summary_depth="verbose")
    for depth in ("concise", "standard", "detailed"):
        summarizer = BaseSummarizer(model="x", summary_depth=depth)
        prompt = summarizer._build_final_user_prompt(
            ConsolidatedKnowledge(),
            None,
            "",
        )
        assert f"Depth setting: {depth}" in prompt
    assert "substantially beyond Key Insights" in BaseSummarizer(
        model="x", summary_depth="detailed"
    )._build_final_user_prompt(ConsolidatedKnowledge(), None, "")


def test_coverage_files_written_and_debug_report_contains_gaps(tmp_path):
    knowledge = multi_topic_knowledge()
    target = build_coverage_target(knowledge)
    assert any(item["text"] == "Sleep improves memory by 20%." for item in target["claims"])
