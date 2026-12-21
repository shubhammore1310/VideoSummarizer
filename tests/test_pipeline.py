from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import (
    SAMPLE_TRANSCRIPT,
    VALID_FINAL_MARKDOWN,
    FakeSummarizer,
    ROOT,
)
from downloader import MediaInfo
from summarizer import HuggingFaceSummarizer, LLMResponse
import pipeline


def _prepare_cached_inputs(tmp_path: Path, stem: str = "video"):
    downloads = tmp_path / "downloads"
    outputs = tmp_path / "outputs"
    downloads.mkdir()
    outputs.mkdir()

    media_path = downloads / f"{stem}.mp4"
    media_path.write_bytes(b"fake video")

    (outputs / f"{stem}.txt").write_text(SAMPLE_TRANSCRIPT, encoding="utf-8")

    media = MediaInfo(
        title="Test Video",
        uploader="Tester",
        duration=14,
        source_url="https://example.com/video",
        media_path=media_path,
    )
    return downloads, outputs, media_path, media


def test_pipeline_with_cached_transcript_debug_and_validate(tmp_path, monkeypatch):
    downloads, outputs, media_path, media = _prepare_cached_inputs(tmp_path)
    monkeypatch.setattr(
        pipeline,
        "download_video",
        lambda url, output_dir, quality="360p": media,
    )
    monkeypatch.setattr(
        pipeline,
        "extract_audio",
        lambda video_path, output_dir: (
            downloads / f"{video_path.stem}.wav"
        ),
    )

    summarizer = FakeSummarizer()
    result = pipeline.process_video(
        "https://example.com/video",
        downloads_dir=downloads,
        outputs_dir=outputs,
        cleanup_media=False,
        debug_summaries=True,
        validate_facts=True,
        summarizer=summarizer,
    )

    assert result.transcript.text
    assert result.summary.output_path.exists()
    assert result.summary.coverage_path and result.summary.coverage_path.exists()
    assert result.summary.provenance_path and result.summary.provenance_path.exists()
    assert result.summary.output_path.read_text(encoding="utf-8").startswith("# Test Video")

    debug_dir = outputs / "debug" / media_path.stem
    expected = {
        "chunks.json",
        "chunk_extractions.json",
        "consolidated_facts.json",
        "final_prompt.txt",
        "final_llm_response.txt",
        "validation_report.json",
        "pipeline_metrics.json",
        "dedup_decisions.json",
        "final_document.json",
        "coverage_report.json",
        "provenance.json",
    }
    assert expected.issubset({path.name for path in debug_dir.iterdir()})

    metrics = json.loads((debug_dir / "pipeline_metrics.json").read_text())
    assert metrics["transcript_reused"] is True
    assert metrics["validate_facts"] is True
    assert metrics["num_chunks"] >= 1
    assert metrics["pipeline_total_duration_s"] >= 0

    report = json.loads((debug_dir / "validation_report.json").read_text())
    assert "grounding" in report
    assert "markdown_post_fix" in report


def test_pipeline_does_not_cleanup_media_on_failure(tmp_path, monkeypatch):
    downloads, outputs, media_path, media = _prepare_cached_inputs(tmp_path)
    monkeypatch.setattr(
        pipeline,
        "download_video",
        lambda url, output_dir, quality="360p": media,
    )
    monkeypatch.setattr(
        pipeline,
        "extract_audio",
        lambda video_path, output_dir: downloads / f"{video_path.stem}.wav",
    )

    class FailingSummarizer(FakeSummarizer):
        def summarize(self, *args, **kwargs):
            raise RuntimeError("document generation failed")

    with pytest.raises(RuntimeError):
        pipeline.process_video(
            "https://example.com/video",
            downloads_dir=downloads,
            outputs_dir=outputs,
            cleanup_media=True,
            summarizer=FailingSummarizer(),
        )

    assert media_path.exists()


def test_pipeline_cleans_media_after_success(tmp_path, monkeypatch):
    downloads, outputs, media_path, media = _prepare_cached_inputs(tmp_path)
    monkeypatch.setattr(
        pipeline,
        "download_video",
        lambda url, output_dir, quality="360p": media,
    )
    monkeypatch.setattr(
        pipeline,
        "extract_audio",
        lambda video_path, output_dir: downloads / f"{video_path.stem}.wav",
    )

    pipeline.process_video(
        "https://example.com/video",
        downloads_dir=downloads,
        outputs_dir=outputs,
        cleanup_media=True,
        summarizer=FakeSummarizer(),
    )
    assert not media_path.exists()


def test_online_summarization_response_parsing():
    class FakeResponse:
        choices = [
            type(
                "Choice",
                (),
                {
                    "message": type("Message", (), {"content": "online answer"})(),
                    "finish_reason": "stop",
                },
            )()
        ]
        usage = {"prompt_tokens": 12, "completion_tokens": 4}

    class FakeClient:
        def chat_completion(self, **kwargs):
            assert kwargs["max_tokens"] == 64
            return FakeResponse()

    summarizer = HuggingFaceSummarizer(
        model="fake/model",
        local_model="fake/model",
        token="fake-token",
        prefer_online=True,
        chunk_max_tokens=50,
        chunk_overlap_tokens=5,
        extraction_max_tokens=256,
        final_max_tokens=256,
        consolidation_max_tokens=256,
        model_context_tokens=4096,
    )
    summarizer._online_checked = True
    summarizer._use_online = True
    summarizer._online_client = FakeClient()
    summarizer._reset_metrics()

    response = summarizer._chat_with_meta("system", "user", 64)
    assert response.content == "online answer"
    assert response.input_tokens == 12
    assert response.output_tokens == 4
    assert summarizer.provider == "huggingface-online"
    assert not response.truncated


def test_local_fallback_when_online_endpoint_fails(monkeypatch):
    class FailingClient:
        def chat_completion(self, **kwargs):
            raise RuntimeError("online endpoint unavailable")

    summarizer = HuggingFaceSummarizer(
        model="fake/model",
        local_model="fake/model",
        token="fake-token",
        prefer_online=True,
        chunk_max_tokens=50,
        chunk_overlap_tokens=5,
        extraction_max_tokens=256,
        final_max_tokens=256,
        consolidation_max_tokens=256,
        model_context_tokens=4096,
    )
    summarizer._online_checked = True
    summarizer._use_online = True
    summarizer._online_client = FailingClient()
    summarizer._reset_metrics()

    monkeypatch.setattr(
        summarizer,
        "_chat_local",
        lambda system, user, max_tokens: LLMResponse(
            content="local answer",
            input_tokens=5,
            output_tokens=2,
        ),
    )

    response = summarizer._chat_with_meta("system", "user", 64)
    assert response.content == "local answer"
    assert summarizer.provider == "huggingface-local"


def test_custom_prompt_is_used(tmp_path):
    custom_prompt = tmp_path / "custom_prompt.txt"
    custom_prompt.write_text("CUSTOM SYSTEM PROMPT", encoding="utf-8")
    summarizer = FakeSummarizer(prompt_path=custom_prompt)
    result = summarizer.summarize(
        SAMPLE_TRANSCRIPT,
        output_dir=tmp_path / "outputs",
        stem="custom",
    )
    assert result.output_path.exists()
    final_calls = [
        call for call in summarizer.calls if call["system"] == "CUSTOM SYSTEM PROMPT"
    ]
    assert final_calls


def test_existing_cli_flags_remain_available():
    result = subprocess.run(
        [sys.executable, str(ROOT / "app" / "main.py"), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    for flag in [
        "--quality",
        "--model",
        "--local-model",
        "--local-only",
        "--whisper-model",
        "--downloads-dir",
        "--outputs-dir",
        "--prompt",
        "--keep-media",
        "--debug-summaries",
        "--validate-facts",
        "--chunk-max-tokens",
        "--chunk-overlap-tokens",
        "--context-tokens",
    ]:
        assert flag in result.stdout


def test_pipeline_optional_factcheck_writes_report_and_section(tmp_path, monkeypatch):
    downloads, outputs, media_path, media = _prepare_cached_inputs(tmp_path)
    monkeypatch.setattr(
        pipeline,
        "download_video",
        lambda url, output_dir, quality="360p": media,
    )
    monkeypatch.setattr(
        pipeline,
        "extract_audio",
        lambda video_path, output_dir: downloads / f"{video_path.stem}.wav",
    )

    class FakeChecker:
        def __init__(self):
            self.called = False

        def verify_claims(self, knowledge, llm_verifier=None):
            self.called = True
            assert knowledge and "topics" in knowledge
            return {
                "generated_at": "2026-01-01T00:00:00+00:00",
                "sources_queried": ["crossref"],
                "summary": {"claims_total": 1},
                "claims": [
                    {
                        "claim_id": "claim_001",
                        "claim": "Switching tasks reduces productivity.",
                        "status": "UNVERIFIED",
                        "timestamp": 4.0,
                        "rationale": "No external sources retrieved.",
                        "sources": [],
                        "errors": [],
                    }
                ],
                "source_errors": [],
            }

    checker = FakeChecker()
    result = pipeline.process_video(
        "https://example.com/video",
        downloads_dir=downloads,
        outputs_dir=outputs,
        cleanup_media=False,
        fact_check=True,
        fact_checker=checker,
        summarizer=FakeSummarizer(),
    )
    assert checker.called
    factcheck_path = outputs / f"{media_path.stem}.factcheck.json"
    assert factcheck_path.exists()
    assert "## External Fact-Check" in result.summary.markdown
    assert "## External Fact-Check" in result.summary.output_path.read_text(encoding="utf-8")
    assert result.summary.metrics["fact_check"] is True
