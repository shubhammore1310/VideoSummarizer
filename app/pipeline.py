from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path

from audio import extract_audio
from downloader import MediaInfo, cleanup_downloaded_media, download_video
from factcheck import FactChecker, render_factcheck_markdown
from summarizer import Summarizer, SummaryResult
from transcriber import Transcriber, TranscriptResult, load_transcript


logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    media: MediaInfo
    transcript: TranscriptResult
    summary: SummaryResult


def _update_debug_metrics(
    debug_dir: Path | None,
    updates: dict[str, object],
) -> None:
    if debug_dir is None:
        return

    metrics_path = Path(debug_dir) / "pipeline_metrics.json"
    data: dict[str, object] = {}

    if metrics_path.exists():
        try:
            data = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = {}

    data.update(updates)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def process_video(
    url: str,
    *,
    quality: str = "360p",
    model: str | None = None,
    local_model: str | None = None,
    prefer_online: bool = True,
    whisper_model: str = "small",
    device: str = "cpu",
    compute_type: str = "int8",
    downloads_dir: Path = Path("downloads"),
    outputs_dir: Path = Path("outputs"),
    prompt_path: Path = Path("prompts/summary_prompt.txt"),
    ocr_text: str = "",
    cleanup_media: bool = True,
    debug_summaries: bool = False,
    validate_facts: bool = False,
    chunk_max_tokens: int | None = None,
    chunk_overlap_tokens: int | None = None,
    extraction_max_tokens: int | None = None,
    final_max_tokens: int | None = None,
    consolidation_max_tokens: int | None = None,
    model_context_tokens: int | None = None,
    semantic_dedup: bool | None = None,
    semantic_high_threshold: float | None = None,
    semantic_review_threshold: float | None = None,
    backend: str | None = None,
    local_backend: str | None = None,
    inference_device: str | None = None,
    precision: str | None = None,
    quantization: str | None = None,
    cpu_threads: int | None = None,
    extraction_model: str | None = None,
    consolidation_model: str | None = None,
    final_model: str | None = None,
    factcheck_model: str | None = None,
    fact_check: bool = False,
    fact_checker: FactChecker | None = None,
    factcheck_sources: tuple[str, ...] | None = None,
    summary_depth: str | None = None,
    include_claim_ids: bool | None = None,
    coverage_repair_attempts: int | None = None,
    cookies_from_browser: str | None = None,
    cookies: str | None = None,
    transcriber: Transcriber | None = None,
    summarizer: Summarizer | None = None,
) -> PipelineResult:
    pipeline_started = time.monotonic()
    downloads_dir = Path(downloads_dir)
    outputs_dir = Path(outputs_dir)

    download_started = time.monotonic()
    download_kwargs: dict[str, object] = {
        "url": url,
        "output_dir": downloads_dir,
        "quality": quality,
    }
    if cookies_from_browser is not None:
        download_kwargs["cookies_from_browser"] = cookies_from_browser
    if cookies is not None:
        download_kwargs["cookies"] = cookies

    media = download_video(**download_kwargs)
    download_duration = time.monotonic() - download_started

    audio_started = time.monotonic()
    audio_path = extract_audio(
        media.media_path,
        output_dir=downloads_dir,
    )
    audio_duration = time.monotonic() - audio_started

    transcript_path = outputs_dir / f"{audio_path.stem}.txt"
    transcript = load_transcript(transcript_path)
    transcript_reused = transcript is not None

    if transcript is not None:
        logger.info("Reusing existing transcript: %s", transcript_path)
    else:
        if transcriber is None:
            transcriber = Transcriber(
                model_name=whisper_model,
                device=device,
                compute_type=compute_type,
            )

        transcript = transcriber.transcribe(
            audio_path,
            output_dir=outputs_dir,
        )

    transcript_input = transcript.text
    try:
        if transcript.transcript_path.exists():
            raw_transcript = transcript.transcript_path.read_text(encoding="utf-8")
            if raw_transcript.strip():
                transcript_input = raw_transcript
    except OSError:
        pass

    debug_dir = (
        outputs_dir / "debug" / audio_path.stem
        if debug_summaries
        else None
    )

    if summarizer is None:
        summarizer = Summarizer(
            model=model,
            local_model=local_model,
            prefer_online=prefer_online,
            prompt_path=prompt_path,
            chunk_max_tokens=chunk_max_tokens,
            chunk_overlap_tokens=chunk_overlap_tokens,
            extraction_max_tokens=extraction_max_tokens,
            final_max_tokens=final_max_tokens,
            consolidation_max_tokens=consolidation_max_tokens,
            model_context_tokens=model_context_tokens,
            semantic_dedup=semantic_dedup,
            semantic_high_threshold=semantic_high_threshold,
            semantic_review_threshold=semantic_review_threshold,
            backend=backend,
            local_backend=local_backend,
            device=inference_device,
            precision=precision,
            quantization=quantization,
            cpu_threads=cpu_threads,
            extraction_model=extraction_model,
            consolidation_model=consolidation_model,
            final_model=final_model,
            factcheck_model=factcheck_model,
            summary_depth=summary_depth,
            include_claim_ids=include_claim_ids,
            coverage_repair_attempts=coverage_repair_attempts,
        )

    metadata = {
        "title": media.title,
        "uploader": media.uploader,
        "duration_seconds": media.duration,
        "source_url": media.source_url,
    }

    summary = summarizer.summarize(
        transcript_input,
        ocr_text=ocr_text,
        metadata=metadata,
        output_dir=outputs_dir,
        stem=audio_path.stem,
        debug=debug_summaries,
        debug_dir=debug_dir,
        validate_facts=validate_facts,
    )

    if fact_check:
        checker = fact_checker
        if checker is None:
            sources = factcheck_sources
            if sources is None:
                env_sources = os.getenv("FACTCHECK_SOURCES")
                if env_sources:
                    sources = tuple(
                        item.strip()
                        for item in env_sources.split(",")
                        if item.strip()
                    )
            checker = FactChecker(sources=sources) if sources else FactChecker()

        verifier = getattr(summarizer, "verify_external_claim", None)
        fact_report = checker.verify_claims(
            summary.knowledge or {"topics": [], "quotes": [], "people": [], "resources": [], "urls": []},
            llm_verifier=verifier,
        )
        factcheck_path = outputs_dir / f"{audio_path.stem}.factcheck.json"
        factcheck_path.parent.mkdir(parents=True, exist_ok=True)
        factcheck_path.write_text(
            json.dumps(fact_report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        summary.metrics["fact_check"] = True
        summary.metrics["factcheck_file"] = str(factcheck_path)

        fact_markdown = render_factcheck_markdown(fact_report)
        if fact_markdown:
            updated_markdown = (
                summary.markdown.rstrip() + "\n\n" + fact_markdown.strip() + "\n"
            )
            summary.markdown = updated_markdown
            summary.output_path.write_text(updated_markdown, encoding="utf-8")

        if debug_dir is not None:
            _update_debug_metrics(
                debug_dir,
                {"fact_check": True, "factcheck_file": str(factcheck_path)},
            )

    if cleanup_media:
        cleanup_downloaded_media(media.media_path)

    total_duration = time.monotonic() - pipeline_started
    _update_debug_metrics(
        debug_dir,
        {
            "pipeline_total_duration_s": round(total_duration, 3),
            "download_duration_s": round(download_duration, 3),
            "audio_duration_s": round(audio_duration, 3),
            "transcript_reused": transcript_reused,
            "validate_facts": validate_facts,
            "debug_summaries": debug_summaries,
            "fact_check": fact_check,
        },
    )

    return PipelineResult(
        media=media,
        transcript=transcript,
        summary=summary,
    )
