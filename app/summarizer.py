from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from chunking import (
    TranscriptChunk,
    chunk_transcript_for_context,
    count_tokens,
    estimate_tokens,
)
from consolidation import (
    consolidate_extractions,
    content_tokens,
    normalize_whitespace,
    numeric_values,
)
from coverage import build_provenance, evaluate_coverage
from extraction import (
    EXTRACTION_SYSTEM_PROMPT,
    ExtractionError,
    extract_chunk,
    parse_json_object,
)
from grounding import (
    filter_verified_quotes,
    sanitize_markdown_quotes,
    validate_grounding,
)
from markdown import (
    MarkdownValidation,
    fix_markdown,
    normalize_markdown,
    render_final_document,
    validate_markdown,
    write_markdown,
)
from quality import sanitize_final_document
from schemas import (
    ChunkExtraction,
    ConsolidatedKnowledge,
    DetailedNote,
    FinalDocument,
    Recommendation,
    ScientificClaimOut,
    Topic,
)


logger = logging.getLogger(__name__)


FACTCHECK_VERIFIER_PROMPT = """You evaluate whether retrieved external sources support or contradict a speaker's claim.

The speaker's claim must not be rewritten. Use ONLY the provided source metadata and abstract snippets.
Never invent references, DOIs, PMIDs, URLs, or findings. A paper title alone does not prove a claim.
Return ONLY valid JSON:
{
  "status": "SUPPORTED|CONTRADICTED|MIXED|UNVERIFIED",
  "rationale": "Brief evidence-based explanation",
  "supporting_source_ids": [1, 2]
}
Use source numbers from the numbered source list. Use UNVERIFIED when evidence is insufficient or speculative.
Return JSON only.
"""


COVERAGE_REPAIR_PROMPT = """You repair coverage gaps in a structured video knowledge document.

Return ONLY valid JSON with any subset of these keys: key_insights, detailed_notes, scientific_claims, actionable_takeaways, final_takeaways.
Include ONLY new entries needed to cover the missing source items supplied.
Use only the supplied missing source details and existing document context. Never invent evidence, numbers, names, or citations.
Preserve numbers, timestamps, limitations, uncertainty, careful scientific attribution, and source_claim_ids when provided.
Detailed notes must expand with explanations, methods, examples, evidence, and context; do not repeat existing content or Key Insights verbatim.
Do not expose internal claim IDs in prose fields; use source_claim_ids only.
Return {} if no additions are needed. Return JSON only, with no markdown fences or commentary.
"""

COVERAGE_PATCH_SCHEMA = {
    "type": "object",
    "properties": {
        "key_insights": {"type": "array", "items": {"type": "object"}},
        "detailed_notes": {"type": "array", "items": {"type": "object"}},
        "scientific_claims": {"type": "array", "items": {"type": "object"}},
        "actionable_takeaways": {"type": "array", "items": {"type": "string"}},
        "final_takeaways": {"type": "array", "items": {"type": "string"}},
    },
}


LEGACY_MARKDOWN_FALLBACK_PROMPT = """You are an expert technical writer. Convert the supplied consolidated structured video knowledge into ONE clean GitHub-flavored Markdown document.

Use only supplied facts. Do not invent quotations, citations, or statistics. Preserve numbers, names, uncertainty, and conflicting claims. Exclude promotions. Do not expose raw JSON or chunk IDs.

Use these exact level-2 headings once each, omitting optional sections when empty:
# [Video Title]
## Executive Summary
## Key Insights
## Detailed Notes
## Scientific Claims and Statistics
## Actionable Takeaways
## Important Quotes
## People and Resources Mentioned
## Final Takeaways

Return only the Markdown document, no code fences or commentary.
"""


SEMANTIC_VERIFIER_PROMPT = """You compare two extracted claims from a video transcript to decide whether they should be merged.

Return ONLY valid JSON: {"relation": "equivalent|complementary|contradictory|unrelated", "reason": "short reason"}

Rules:
- equivalent: same core claim and meaning, with no conflicting numbers, units, dates, negations, conditions, or named entities.
- complementary: related but each adds distinct information; must NOT be merged.
- contradictory: they make conflicting assertions; must NOT be merged.
- unrelated: different claims.
Return JSON only.
"""


SHRINK_PROMPT = """You are compacting structured knowledge extracted from a video transcript.

Merge duplicate or closely related topics and claims while preserving every unique fact, statistic, number, quotation, name, URL, resource, evidence excerpt, timestamp, and source chunk reference.
Do not drop unique claims. Do not invent or alter facts.
If numerical claims conflict, keep both and mark nothing as verified.
Return ONLY valid JSON matching this schema:
{
  "topics": [
    {
      "name": "Topic",
      "explanation": "Explanation",
      "claims": [
        {
          "text": "Claim",
          "evidence": "Exact transcript evidence",
          "timestamp": 0.0,
          "attribution": "speaker",
          "claim_type": "fact",
          "chunk_id": 1,
          "source_chunk_ids": [1],
          "additional_evidence": [],
          "source_timestamps": []
        }
      ],
      "examples": [],
      "recommendations": []
    }
  ],
  "quotes": [],
  "people": [],
  "resources": [],
  "urls": []
}
Return JSON only, with no markdown fences or commentary.
"""


class PermanentOnlineError(RuntimeError):
    pass


@dataclass
class LLMResponse:
    content: str
    finish_reason: str = "stop"
    input_tokens: int | None = None
    output_tokens: int | None = None
    duration_s: float = 0.0
    truncated: bool = False


@dataclass
class SummaryResult:
    markdown: str
    model: str
    output_path: Path
    provider: str = "unknown"
    metrics: dict[str, Any] = field(default_factory=dict)
    validation_report: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)
    knowledge: dict[str, Any] | None = None
    structured_document: dict[str, Any] | None = None
    coverage_report: dict[str, Any] | None = None
    quality_report: dict[str, Any] | None = None
    coverage_path: Path | None = None
    provenance_path: Path | None = None


DEFAULT_PROMPT_PATH = (
    Path(__file__).resolve().parents[1] / "prompts" / "summary_prompt.txt"
)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("Invalid %s=%r; using default %d", name, raw, default)
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("Invalid %s=%r; using default %s", name, raw, default)
        return default


# Compatibility aliases for callers that imported the old prompt constants.
CHUNK_PROMPT = EXTRACTION_SYSTEM_PROMPT
CONSOLIDATE_PROMPT = SHRINK_PROMPT


def split_text(
    text: str,
    max_chars: int = 9000,
    overlap_chars: int = 400,
) -> list[str]:
    """Legacy character-based splitter kept for compatibility."""

    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    start = 0
    length = len(text)

    while start < length:
        end = min(start + max_chars, length)

        if end < length:
            search_from = start + max_chars // 2
            boundary = text.rfind("\n\n", search_from, end)
            if boundary == -1:
                boundary = text.rfind("\n", search_from, end)
            if boundary == -1:
                boundary = text.rfind(". ", search_from, end)
                if boundary != -1:
                    boundary += 1
            if boundary > start:
                end = boundary

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= length:
            break

        start = max(end - overlap_chars, start + 1)

    return chunks


class BaseSummarizer:
    def __init__(
        self,
        model: str,
        prompt_path: Path = Path("prompts/summary_prompt.txt"),
        max_chunk_chars: int = 9000,
        chunk_overlap: int = 400,
        temperature: float = 0.2,
        *,
        chunk_max_tokens: int | None = None,
        chunk_overlap_tokens: int | None = None,
        extraction_max_tokens: int | None = None,
        final_max_tokens: int | None = None,
        consolidation_max_tokens: int | None = None,
        model_context_tokens: int | None = None,
        extraction_retries: int | None = None,
        token_counter: Callable[[str], int] | None = None,
        max_regeneration_attempts: int = 1,
        structured_output: bool | None = None,
        final_structured_retries: int | None = None,
        semantic_dedup: bool | None = None,
        semantic_high_threshold: float | None = None,
        semantic_review_threshold: float | None = None,
        semantic_matcher: Any = None,
        semantic_verifier: Callable[[str, str], Any] | None = None,
        embedding_model: str | None = None,
        embedding_cache_path: Path | None = None,
        backend: str | None = None,
        local_backend: str | None = None,
        device: str | None = None,
        precision: str | None = None,
        quantization: str | None = None,
        cpu_threads: int | None = None,
        extraction_model: str | None = None,
        consolidation_model: str | None = None,
        final_model: str | None = None,
        factcheck_model: str | None = None,
        summary_depth: str | None = None,
        include_claim_ids: bool | None = None,
        coverage_repair_attempts: int | None = None,
    ):
        self.model = model
        self.prompt_path = Path(prompt_path)
        self.max_chunk_chars = max_chunk_chars
        self.chunk_overlap = chunk_overlap
        self.temperature = temperature
        self.provider = "unknown"
        self.token_counter = token_counter
        self._token_counter_cache: Callable[[str], int] | None = None
        self.max_regeneration_attempts = max(0, int(max_regeneration_attempts))

        if semantic_dedup is None:
            raw_semantic = os.getenv("SEMANTIC_DEDUP", "false").strip().lower()
            semantic_dedup = raw_semantic in {"1", "true", "yes", "on"}
        self.semantic_dedup = bool(semantic_dedup)
        self.semantic_high_threshold = float(
            semantic_high_threshold
            if semantic_high_threshold is not None
            else _env_float("SEMANTIC_HIGH_THRESHOLD", 0.92)
        )
        self.semantic_review_threshold = float(
            semantic_review_threshold
            if semantic_review_threshold is not None
            else _env_float("SEMANTIC_REVIEW_THRESHOLD", 0.80)
        )
        if self.semantic_high_threshold < self.semantic_review_threshold:
            raise ValueError(
                "SEMANTIC_HIGH_THRESHOLD must be >= SEMANTIC_REVIEW_THRESHOLD."
            )
        self.semantic_matcher = semantic_matcher
        self.semantic_verifier = semantic_verifier
        self.embedding_model = embedding_model or os.getenv("EMBEDDING_MODEL")
        self.embedding_cache_path = embedding_cache_path

        self.backend = (backend or os.getenv("INFERENCE_BACKEND") or "auto").strip().lower()
        if self.backend not in {"auto", "transformers", "vllm", "llamacpp", "hf-online"}:
            raise ValueError(
                "backend must be one of: auto, transformers, vllm, llamacpp, hf-online"
            )
        self.local_backend = (
            local_backend
            or os.getenv("LOCAL_BACKEND")
            or "transformers"
        ).strip().lower()
        if self.local_backend not in {"transformers", "vllm", "llamacpp"}:
            raise ValueError("local_backend must be one of: transformers, vllm, llamacpp")
        self.device = (device or os.getenv("DEVICE") or "auto").strip().lower()
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be one of: auto, cpu, cuda")
        self.precision = (precision or os.getenv("DTYPE") or "auto").strip().lower()
        self.quantization = (quantization or os.getenv("QUANTIZATION") or "none").strip().lower()
        self.cpu_threads = (
            int(cpu_threads)
            if cpu_threads is not None
            else (int(os.getenv("CPU_THREADS")) if os.getenv("CPU_THREADS") else None)
        )
        self.extraction_model = extraction_model or os.getenv("EXTRACTION_MODEL") or self.model
        self.consolidation_model = consolidation_model or os.getenv("CONSOLIDATION_MODEL") or self.model
        self.final_model = final_model or os.getenv("FINAL_MODEL") or self.extraction_model
        self.factcheck_model = factcheck_model or os.getenv("FACTCHECK_MODEL") or self.model
        self._active_model = self.model
        self._active_response_format: Any = None

        self.summary_depth = (
            summary_depth or os.getenv("SUMMARY_DEPTH") or "standard"
        ).strip().lower()
        if self.summary_depth not in {"concise", "standard", "detailed"}:
            raise ValueError("summary_depth must be one of: concise, standard, detailed")
        if include_claim_ids is None:
            include_claim_ids = os.getenv("INCLUDE_CLAIM_IDS", "false").strip().lower() in {
                "1", "true", "yes", "on",
            }
        self.include_claim_ids = bool(include_claim_ids)
        self.coverage_repair_attempts = int(
            coverage_repair_attempts
            if coverage_repair_attempts is not None
            else _env_int("COVERAGE_REPAIR_ATTEMPTS", 1)
        )
        if self.coverage_repair_attempts < 0:
            raise ValueError("COVERAGE_REPAIR_ATTEMPTS must be >= 0.")

        if not self.prompt_path.exists():
            raise FileNotFoundError(self.prompt_path)

        self.prompt = self.prompt_path.read_text(encoding="utf-8").strip()

        if structured_output is None:
            try:
                structured_output = (
                    self.prompt_path.resolve() == DEFAULT_PROMPT_PATH.resolve()
                )
            except OSError:
                structured_output = False
        self.structured_output = bool(structured_output)
        self.final_structured_retries = int(
            final_structured_retries
            if final_structured_retries is not None
            else _env_int("FINAL_STRUCTURED_RETRIES", 1)
        )
        if self.final_structured_retries < 0:
            raise ValueError("FINAL_STRUCTURED_RETRIES must be >= 0.")

        self.model_context_tokens = int(
            model_context_tokens
            if model_context_tokens is not None
            else _env_int("MODEL_CONTEXT_TOKENS", 32768)
        )
        if self.model_context_tokens <= 128:
            raise ValueError("MODEL_CONTEXT_TOKENS is too small.")

        self.prompt_reserve_tokens = min(
            512,
            max(64, self.model_context_tokens // 8),
        )

        legacy_chunk_tokens = None
        if chunk_max_tokens is None and max_chunk_chars != 9000:
            legacy_chunk_tokens = max(1, int(max_chunk_chars) // 4)
        self.chunk_max_tokens = int(
            chunk_max_tokens
            if chunk_max_tokens is not None
            else (
                legacy_chunk_tokens
                if legacy_chunk_tokens is not None
                else _env_int("CHUNK_MAX_TOKENS", 2500)
            )
        )
        if self.chunk_max_tokens <= 0:
            raise ValueError("CHUNK_MAX_TOKENS must be greater than 0.")

        legacy_overlap_tokens = None
        if chunk_overlap_tokens is None and chunk_overlap != 400:
            legacy_overlap_tokens = max(0, int(chunk_overlap) // 4)
        self.chunk_overlap_tokens = int(
            chunk_overlap_tokens
            if chunk_overlap_tokens is not None
            else (
                legacy_overlap_tokens
                if legacy_overlap_tokens is not None
                else _env_int("CHUNK_OVERLAP_TOKENS", 150)
            )
        )
        if self.chunk_overlap_tokens < 0:
            raise ValueError("CHUNK_OVERLAP_TOKENS must be >= 0.")
        if self.chunk_overlap_tokens >= self.chunk_max_tokens:
            raise ValueError(
                "CHUNK_OVERLAP_TOKENS must be smaller than CHUNK_MAX_TOKENS."
            )

        requested_limits = {
            "EXTRACTION_MAX_TOKENS": int(
                extraction_max_tokens
                if extraction_max_tokens is not None
                else _env_int("EXTRACTION_MAX_TOKENS", 2048)
            ),
            "FINAL_MAX_TOKENS": int(
                final_max_tokens
                if final_max_tokens is not None
                else _env_int("FINAL_MAX_TOKENS", 4096)
            ),
            "CONSOLIDATION_MAX_TOKENS": int(
                consolidation_max_tokens
                if consolidation_max_tokens is not None
                else _env_int("CONSOLIDATION_MAX_TOKENS", 3072)
            ),
        }

        max_allowed_output = max(
            64,
            self.model_context_tokens - self.prompt_reserve_tokens - 64,
        )
        fitted: dict[str, int] = {}

        for name, value in requested_limits.items():
            if value <= 0:
                raise ValueError(f"{name} must be greater than 0.")
            if value > max_allowed_output:
                logger.warning(
                    "%s=%d exceeds available room in context window %d; clamping to %d.",
                    name,
                    value,
                    self.model_context_tokens,
                    max_allowed_output,
                )
                value = max_allowed_output
            fitted[name] = value

        self.extraction_max_tokens = fitted["EXTRACTION_MAX_TOKENS"]
        self.final_max_tokens = fitted["FINAL_MAX_TOKENS"]
        self.consolidation_max_tokens = fitted["CONSOLIDATION_MAX_TOKENS"]

        extraction_prompt_tokens = estimate_tokens(EXTRACTION_SYSTEM_PROMPT) + 256
        available_chunk_input = (
            self.model_context_tokens
            - self.extraction_max_tokens
            - extraction_prompt_tokens
        )
        if available_chunk_input < 64:
            raise ValueError(
                "Model context window is too small for extraction output and chunk input."
            )
        if self.chunk_max_tokens > available_chunk_input:
            logger.warning(
                "CHUNK_MAX_TOKENS=%d exceeds safe context budget %d; clamping.",
                self.chunk_max_tokens,
                available_chunk_input,
            )
            self.chunk_max_tokens = available_chunk_input
            if self.chunk_overlap_tokens >= self.chunk_max_tokens:
                self.chunk_overlap_tokens = max(0, self.chunk_max_tokens // 4)

        self.extraction_retries = int(
            extraction_retries
            if extraction_retries is not None
            else _env_int("EXTRACTION_RETRIES", 2)
        )
        if self.extraction_retries < 0:
            raise ValueError("EXTRACTION_RETRIES must be >= 0.")

        self.metrics: dict[str, Any] = {}

    def _reset_metrics(self) -> None:
        self.metrics = {
            "model": self.model,
            "num_chunks": 0,
            "extraction_successes": 0,
            "extraction_failures": 0,
            "extraction_retries": 0,
            "consolidation_calls": 0,
            "llm_requests": 0,
            "llm_request_durations_s": [],
            "input_tokens_total": 0,
            "output_tokens_total": 0,
            "truncated_responses": 0,
            "regeneration_attempts": 0,
            "merged_duplicate_claims": 0,
            "merged_duplicate_topics": 0,
            "extracted_claims": 0,
            "consolidated_claims": 0,
            "unsupported_claims": 0,
            "unverified_quotes": 0,
            "provider": None,
            "final_format": "unknown",
            "final_structured_retries": 0,
            "final_structured_fallbacks": 0,
            "summarization_duration_s": 0.0,
            "backend": self.backend,
            "device": self.device,
            "precision": self.precision,
            "stage_models": {
                "extraction": self.extraction_model,
                "consolidation": self.consolidation_model,
                "final": self.final_model,
                "factcheck": self.factcheck_model,
            },
            "peak_ram_mb": 0.0,
            "peak_vram_mb": None,
            "summary_depth": self.summary_depth,
            "include_claim_ids": self.include_claim_ids,
            "coverage_repair_attempts": 0,
            "coverage_ok": False,
        }

    def _get_token_counter(self) -> Callable[[str], int]:
        if self.token_counter is not None:
            return self.token_counter
        if self._token_counter_cache is None:
            self._token_counter_cache = estimate_tokens
        return self._token_counter_cache

    def _count_tokens(self, text: str) -> int:
        return count_tokens(text, self._get_token_counter())

    def _chat(self, system: str, user: str, max_tokens: int | None = None) -> str:
        return self._chat_with_meta(system, user, max_tokens).content

    def _chat_with_meta(
        self,
        system: str,
        user: str,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        # Compatibility path for subclasses that only override _chat().
        if type(self)._chat is not BaseSummarizer._chat:
            started = time.monotonic()
            content = self._chat(system, user)
            return LLMResponse(
                content=content,
                duration_s=time.monotonic() - started,
            )
        raise NotImplementedError

    def _model_for_stage(self, stage: str) -> str:
        stage = stage.lower()
        if stage.startswith("extraction"):
            return self.extraction_model
        if "consolidation" in stage or "shrink" in stage:
            return self.consolidation_model
        if "semantic" in stage:
            return self.consolidation_model
        if "factcheck" in stage or "fact-check" in stage:
            return self.factcheck_model
        if stage.startswith("final"):
            return self.final_model
        return self.model

    def _call_llm(
        self,
        system: str,
        user: str,
        max_tokens: int,
        *,
        stage: str,
        response_format: Any = None,
    ) -> LLMResponse:
        prompt_tokens = self._count_tokens(system) + self._count_tokens(user)
        if prompt_tokens + max_tokens > self.model_context_tokens:
            raise RuntimeError(
                f"{stage} prompt ({prompt_tokens} tokens) plus max output "
                f"({max_tokens}) exceeds context window "
                f"({self.model_context_tokens})."
            )

        previous_model = self._active_model
        previous_format = self._active_response_format
        self._active_model = self._model_for_stage(stage)
        self._active_response_format = response_format
        try:
            response = self._chat_with_meta(system, user, max_tokens)
        finally:
            self._active_model = previous_model
            self._active_response_format = previous_format
        input_tokens = (
            response.input_tokens
            if response.input_tokens is not None
            else prompt_tokens
        )
        output_tokens = (
            response.output_tokens
            if response.output_tokens is not None
            else self._count_tokens(response.content)
        )

        self.metrics["llm_requests"] += 1
        self.metrics["llm_request_durations_s"].append(
            round(response.duration_s, 3)
        )
        self.metrics["input_tokens_total"] += int(input_tokens)
        self.metrics["output_tokens_total"] += int(output_tokens)

        if response.truncated:
            self.metrics["truncated_responses"] += 1
            logger.warning("%s response was likely truncated.", stage)

        if response.output_tokens is None:
            response.output_tokens = int(output_tokens)
        if response.input_tokens is None:
            response.input_tokens = int(input_tokens)

        return response

    def _backend_metrics(self) -> dict[str, Any]:
        try:
            from inference import peak_ram_mb, peak_vram_mb

            return {
                "peak_ram_mb": peak_ram_mb(),
                "peak_vram_mb": peak_vram_mb(),
                "backend": self.backend,
                "device": self.device,
            }
        except Exception:
            return {}

    @staticmethod
    def _format_metadata(metadata: dict[str, Any] | None) -> str:
        if not metadata:
            return ""
        lines = []
        for key, value in metadata.items():
            if value is None or value == "":
                continue
            label = str(key).replace("_", " ").title()
            lines.append(f"- {label}: {value}")
        if not lines:
            return ""
        return "## Video Metadata\n" + "\n".join(lines)

    def _build_final_user_prompt(
        self,
        knowledge: ConsolidatedKnowledge,
        metadata: dict[str, Any] | None,
        ocr_text: str,
    ) -> str:
        parts: list[str] = []
        metadata_block = self._format_metadata(metadata)
        if metadata_block:
            parts.append(metadata_block)

        facts_json = knowledge.model_dump_json(indent=2)
        parts.append(
            "## Consolidated Structured Knowledge\n"
            "Use this structured extraction as the authoritative source. "
            "Do not invent information beyond it. Preserve evidence, timestamps, "
            "numbers, uncertainty, and attributions.\n"
            "```json\n"
            + facts_json
            + "\n```"
        )

        depth_instructions = {
            "concise": (
                "Keep wording tight and prioritize important supported points while preserving "
                "key explanations, actionable details, numerical findings, and speaker qualifications. "
                "Concise means presentation brevity, not silently omitting important source facts or inventing less."
            ),
            "standard": (
                "Use balanced depth: concise distinct insights plus substantive Detailed Notes with "
                "explanations, concrete examples, methods, evidence, numerical findings, speaker "
                "qualifications, and limitations when present. Detailed Notes should expand beyond "
                "Key Insights rather than repeat them; avoid generic filler and never invent facts."
            ),
            "detailed": (
                "Prioritize information coverage over extreme brevity. Provide thorough explanations, "
                "methods/procedures, study details, concrete examples, evidence context, relationships "
                "between concepts, actionable details, numerical results, speaker qualifications, and "
                "limitations when present. Detailed Notes must expand substantially beyond Key Insights, be longer and more "
                "explanatory than them, and not be a restatement. Avoid generic filler and "
                "never invent missing information."
            ),
        }[self.summary_depth]
        parts.append(
            "## Presentation Depth\n"
            f"Depth setting: {self.summary_depth}. {depth_instructions}\n"
            "Depth controls presentation detail only; never fabricate missing content."
        )

        if ocr_text.strip():
            parts.append("## OCR Text\n" + ocr_text.strip())

        return "\n\n".join(parts)

    @staticmethod
    def _write_json(path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @staticmethod
    def _write_text(path: Path, data: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data, encoding="utf-8")

    def _split_large_topics(
        self,
        topics: list[Topic],
        max_tokens_per_item: int,
    ) -> list[Topic]:
        result: list[Topic] = []

        for topic in topics:
            topic_tokens = self._count_tokens(topic.model_dump_json())
            if topic_tokens <= max_tokens_per_item:
                result.append(topic)
                continue

            current_claims = []
            part_index = 0

            for claim in topic.claims:
                candidate = current_claims + [claim]
                candidate_topic = Topic(
                    name=topic.name,
                    explanation=topic.explanation if part_index == 0 else "",
                    claims=candidate,
                    examples=topic.examples if part_index == 0 else [],
                    methods=getattr(topic, "methods", []) if part_index == 0 else [],
                    recommendations=topic.recommendations if part_index == 0 else [],
                    limitations=getattr(topic, "limitations", []) if part_index == 0 else [],
                )
                if current_claims and (
                    self._count_tokens(candidate_topic.model_dump_json())
                    > max_tokens_per_item
                ):
                    result.append(
                        Topic(
                            name=topic.name,
                            explanation=topic.explanation if part_index == 0 else "",
                            claims=current_claims,
                            examples=topic.examples if part_index == 0 else [],
                            methods=getattr(topic, "methods", []) if part_index == 0 else [],
                            recommendations=(
                                topic.recommendations if part_index == 0 else []
                            ),
                            limitations=getattr(topic, "limitations", []) if part_index == 0 else [],
                        )
                    )
                    part_index += 1
                    current_claims = [claim]
                else:
                    current_claims = candidate

            if current_claims:
                result.append(
                    Topic(
                        name=topic.name,
                        explanation=topic.explanation if part_index == 0 else "",
                        claims=current_claims,
                        examples=topic.examples if part_index == 0 else [],
                        methods=getattr(topic, "methods", []) if part_index == 0 else [],
                        recommendations=topic.recommendations if part_index == 0 else [],
                        limitations=getattr(topic, "limitations", []) if part_index == 0 else [],
                    )
                )

        return result

    def _group_topics(
        self,
        topics: list[Topic],
        max_group_tokens: int,
    ) -> list[list[Topic]]:
        split_topics = self._split_large_topics(topics, max(max_group_tokens // 2, 256))
        groups: list[list[Topic]] = []
        current: list[Topic] = []
        current_tokens = 0

        for topic in split_topics:
            tokens = self._count_tokens(topic.model_dump_json())

            if current and current_tokens + tokens > max_group_tokens:
                groups.append(current)
                current = [topic]
                current_tokens = tokens
            else:
                current.append(topic)
                current_tokens += tokens

        if current:
            groups.append(current)

        return groups

    def _condense_knowledge_group(
        self,
        group: list[Topic],
    ) -> list[Topic]:
        payload = {
            "topics": [topic.model_dump() for topic in group],
            "quotes": [],
            "people": [],
            "resources": [],
            "urls": [],
        }
        user = json.dumps(payload, indent=2)
        last_error: Exception | None = None

        for attempt in range(self.extraction_retries + 1):
            try:
                response = self._call_llm(
                    SHRINK_PROMPT,
                    user,
                    self.consolidation_max_tokens,
                    stage="consolidation",
                )
                data = parse_json_object(response.content)
                knowledge = ConsolidatedKnowledge.model_validate(data)
                return knowledge.topics
            except Exception as exc:
                last_error = exc
                if attempt >= self.extraction_retries:
                    break
                user = (
                    user
                    + "\n\nYour previous response was invalid JSON or did not match the schema."
                    + f"\nError: {exc}"
                    + "\nReturn ONLY valid JSON matching the schema."
                )

        raise ExtractionError(
            f"Failed to consolidate structured knowledge group: {last_error}"
        )

    def _shrink_knowledge(
        self,
        knowledge: ConsolidatedKnowledge,
        max_tokens: int,
    ) -> ConsolidatedKnowledge:
        current = knowledge.model_copy(deep=True)

        for _ in range(2):
            if self._count_tokens(current.model_dump_json(indent=2)) <= max_tokens:
                return current

            system_tokens = self._count_tokens(SHRINK_PROMPT)
            group_budget = (
                self.model_context_tokens
                - self.consolidation_max_tokens
                - system_tokens
                - 128
            )
            if group_budget < 128:
                raise RuntimeError(
                    "Context window is too small for consolidation of structured knowledge."
                )

            logger.info(
                "Consolidated knowledge exceeds final prompt budget; condensing in groups."
            )
            groups = self._group_topics(current.topics, group_budget)

            if not groups:
                break

            condensed_groups: list[Topic] = []

            for group in groups:
                self.metrics["consolidation_calls"] += 1
                condensed_groups.extend(self._condense_knowledge_group(group))

            combined_extractions: list[ChunkExtraction] = []
            for index, topic in enumerate(condensed_groups, start=1):
                combined_extractions.append(
                    ChunkExtraction(
                        chunk_id=index,
                        topics=[topic],
                    )
                )

            merged, _ = consolidate_extractions(combined_extractions)
            current = ConsolidatedKnowledge(
                topics=merged.topics,
                quotes=current.quotes,
                people=current.people,
                resources=current.resources,
                urls=current.urls,
            )

        if self._count_tokens(current.model_dump_json(indent=2)) > max_tokens:
            raise RuntimeError(
                "Consolidated structured knowledge still exceeds the final "
                "prompt budget after compaction. Increase MODEL_CONTEXT_TOKENS "
                "or reduce FINAL_MAX_TOKENS."
            )

        return current

    def _validate_final_budget(
        self,
        knowledge: ConsolidatedKnowledge,
        metadata: dict[str, Any] | None,
        ocr_text: str,
    ) -> tuple[ConsolidatedKnowledge, str, str]:
        system_tokens = self._count_tokens(self.prompt)
        max_input_tokens = (
            self.model_context_tokens
            - self.final_max_tokens
            - system_tokens
            - 64
        )
        if max_input_tokens < 128:
            raise RuntimeError(
                "Context window is too small for the final generation step."
            )

        adjusted = knowledge
        user = self._build_final_user_prompt(adjusted, metadata, ocr_text)
        overhead = self._count_tokens(
            self._build_final_user_prompt(
                ConsolidatedKnowledge(),
                metadata,
                ocr_text,
            )
        )

        if self._count_tokens(user) > max_input_tokens:
            knowledge_budget = max(128, max_input_tokens - overhead)
            adjusted = self._shrink_knowledge(adjusted, knowledge_budget)
            user = self._build_final_user_prompt(adjusted, metadata, ocr_text)

        if self._count_tokens(user) > max_input_tokens:
            raise RuntimeError(
                "Final prompt exceeds available context budget even after compaction."
            )

        return adjusted, self.prompt, user

    def verify_external_claim(
        self,
        claim_text: str,
        sources: list[dict[str, Any]],
    ) -> str:
        lines = []
        for index, source in enumerate(sources, start=1):
            parts = [
                f"[{index}] provider={source.get('provider')}",
                f"title={source.get('title')}",
            ]
            if source.get("published_date"):
                parts.append(f"published={source.get('published_date')}")
            if source.get("doi"):
                parts.append(f"doi={source.get('doi')}")
            if source.get("pmid"):
                parts.append(f"pmid={source.get('pmid')}")
            if source.get("url"):
                parts.append(f"url={source.get('url')}")
            if source.get("abstract_snippet"):
                parts.append(f"abstract={source.get('abstract_snippet')[:600]}")
            lines.append(" | ".join(parts))

        user = (
            "Speaker claim (do not rewrite):\n"
            + claim_text
            + "\n\nRetrieved sources:\n"
            + "\n".join(lines)
            + "\n\nReturn JSON only."
        )
        response = self._call_llm(
            FACTCHECK_VERIFIER_PROMPT,
            user,
            384,
            stage="factcheck",
        )
        return response.content

    def _verify_claim_relation(self, left_text: str, right_text: str) -> str:
        if self.semantic_verifier is not None:
            return str(self.semantic_verifier(left_text, right_text))

        user = (
            "Claim A:\n" + left_text
            + "\n\nClaim B:\n" + right_text
            + "\n\nReturn only JSON with relation and reason."
        )
        try:
            response = self._call_llm(
                SEMANTIC_VERIFIER_PROMPT,
                user,
                192,
                stage="semantic-verification",
            )
            data = parse_json_object(response.content)
            relation = str(data.get("relation", "unrelated")).strip().lower()
            if relation in {"equivalent", "complementary", "contradictory", "unrelated"}:
                return relation
            return "unrelated"
        except Exception as exc:
            logger.warning("Semantic verification failed: %s", exc)
            return "unrelated"

    @staticmethod
    def _looks_like_markdown(text: str) -> bool:
        stripped = (text or "").strip()
        if stripped.startswith("```"):
            stripped = stripped.strip("`").strip()
        return stripped.startswith("# ") or "\n## " in stripped

    def _generate_final_markdown(
        self,
        final_system: str,
        final_user: str,
        ocr_text: str,
        *,
        stage: str,
    ) -> tuple[LLMResponse, str, bool, FinalDocument | None]:
        if not self.structured_output:
            response = self._call_llm(
                final_system,
                final_user,
                self.final_max_tokens,
                stage=stage,
            )
            return response, response.content, False, None

        attempts = self.final_structured_retries + 1
        current_user = final_user
        last_response: LLMResponse | None = None
        last_error: Exception | None = None

        for attempt in range(attempts):
            call_stage = stage if attempt == 0 else f"{stage}-retry"
            if attempt > 0:
                self.metrics["final_structured_retries"] += 1
            response = self._call_llm(
                final_system,
                current_user,
                self.final_max_tokens,
                stage=call_stage,
                response_format=FinalDocument.model_json_schema(),
            )
            last_response = response

            try:
                data = parse_json_object(response.content)
                document = FinalDocument.model_validate(data)
                markdown_text = render_final_document(
                    document,
                    has_ocr=bool(ocr_text.strip()),
                    include_claim_ids=self.include_claim_ids,
                )
                return response, markdown_text, True, document
            except Exception as exc:
                last_error = exc
                if attempt >= attempts - 1:
                    break
                logger.warning(
                    "Structured final document attempt %d failed: %s. Retrying with corrective prompt.",
                    attempt + 1,
                    exc,
                )
                snippet = (response.content or "")[:1200]
                current_user = (
                    final_user
                    + "\n\nYour previous response was invalid JSON or did not match the FinalDocument schema."
                    + f"\nValidation error: {exc}"
                    + f"\nPrevious response (truncated):\n{snippet}"
                    + "\n\nReturn ONLY one corrected, complete JSON object matching the required schema. "
                    "Do not include markdown fences or commentary."
                )

        if last_response is not None and self._looks_like_markdown(last_response.content):
            logger.warning(
                "Structured final JSON failed after %d attempt(s); falling back to legacy Markdown validation.",
                attempts,
            )
            self.metrics["final_structured_fallbacks"] += 1
            return last_response, last_response.content, False, None

        logger.warning(
            "Structured final JSON failed after %d attempt(s): %s. Requesting legacy Markdown fallback.",
            attempts,
            last_error,
        )
        self.metrics["final_structured_fallbacks"] += 1
        fallback_response = self._call_llm(
            LEGACY_MARKDOWN_FALLBACK_PROMPT,
            final_user,
            self.final_max_tokens,
            stage=f"{stage}-markdown-fallback",
        )
        if fallback_response.content.strip():
            return fallback_response, fallback_response.content, False, None

        raise RuntimeError(
            f"Failed to generate a valid structured final document after "
            f"{attempts} attempt(s): {last_error}"
        )

    def _prepare_final_output(
        self,
        final_markdown: str,
        final_document: FinalDocument | None,
        knowledge: ConsolidatedKnowledge,
        metadata: dict[str, Any] | None,
        transcript: str,
        ocr_text: str,
        *,
        is_truncated: bool = False,
    ) -> tuple[
        FinalDocument | None,
        str,
        str,
        MarkdownValidation,
        MarkdownValidation,
        dict[str, Any],
        dict[str, Any] | None,
    ]:
        quality_report: dict[str, Any] | None = None
        candidate_markdown = final_markdown

        if final_document is not None:
            final_document, quality_report = sanitize_final_document(
                final_document,
                knowledge,
                metadata,
                transcript,
            )
            candidate_markdown = render_final_document(
                final_document,
                has_ocr=bool(ocr_text.strip()),
                include_claim_ids=self.include_claim_ids,
            )

        raw_markdown, markdown_quote_report = sanitize_markdown_quotes(
            candidate_markdown,
            transcript,
        )
        pre_validation = validate_markdown(
            raw_markdown,
            has_ocr=bool(ocr_text.strip()),
            is_truncated=is_truncated,
        )
        fixed_markdown, fixed_validation = fix_markdown(
            raw_markdown,
            has_ocr=bool(ocr_text.strip()),
            is_truncated=is_truncated,
            include_claim_ids=self.include_claim_ids,
        )
        return (
            final_document,
            raw_markdown,
            fixed_markdown,
            pre_validation,
            fixed_validation,
            markdown_quote_report,
            quality_report,
        )

    @staticmethod
    def _merge_coverage_patch(
        document: FinalDocument,
        patch_data: dict[str, Any],
    ) -> FinalDocument:
        base = {
            "title": document.title,
            "executive_summary": document.executive_summary,
        }
        for key in (
            "key_insights",
            "detailed_notes",
            "scientific_claims",
            "actionable_takeaways",
            "final_takeaways",
        ):
            if key in patch_data:
                base[key] = patch_data[key]

        patch = FinalDocument.model_validate(base)
        merged = document.model_copy(deep=True)

        def norm(value: str) -> str:
            return " ".join(str(value).lower().split())

        existing_insights = {
            (norm(item.title), norm(item.explanation))
            for item in merged.key_insights
        }
        for item in patch.key_insights:
            if not item.title.strip() and not item.explanation.strip():
                continue
            key = (norm(item.title), norm(item.explanation))
            if key not in existing_insights:
                merged.key_insights.append(item)
                existing_insights.add(key)

        topic_index = {
            norm(note.topic): index for index, note in enumerate(merged.detailed_notes)
        }
        for note in patch.detailed_notes:
            if not note.content.strip():
                continue
            key = norm(note.topic)
            if key in topic_index:
                existing = merged.detailed_notes[topic_index[key]]
                if norm(note.content) not in norm(existing.content):
                    existing.content = (
                        existing.content.rstrip() + " " + note.content.lstrip()
                    ).strip()
                for claim_id in note.source_claim_ids:
                    if claim_id not in existing.source_claim_ids:
                        existing.source_claim_ids.append(claim_id)
            else:
                merged.detailed_notes.append(note)
                topic_index[key] = len(merged.detailed_notes) - 1

        existing_claims = {norm(item.claim) for item in merged.scientific_claims}
        for item in patch.scientific_claims:
            if not item.claim.strip():
                continue
            key = norm(item.claim)
            if key not in existing_claims:
                merged.scientific_claims.append(item)
                existing_claims.add(key)

        for field_name in ("actionable_takeaways", "final_takeaways"):
            target = list(getattr(merged, field_name))
            existing = {norm(item) for item in target}
            for item in getattr(patch, field_name):
                if item.strip() and norm(item) not in existing:
                    target.append(item)
                    existing.add(norm(item))
            setattr(merged, field_name, target)

        return merged

    def _repair_coverage_gaps(
        self,
        document: FinalDocument,
        coverage_report: dict[str, Any],
        knowledge: ConsolidatedKnowledge,
        metadata: dict[str, Any] | None,
        ocr_text: str,
    ) -> FinalDocument:
        missing = coverage_report.get("missing", {})
        if not any(missing.values()):
            return document

        claim_lookup = {
            claim.claim_id: claim
            for topic in knowledge.topics
            for claim in topic.claims
            if claim.claim_id
        }
        topic_lookup = {topic.name.lower(): topic for topic in knowledge.topics}
        enriched_missing: dict[str, list[dict[str, Any]]] = {}

        for category, items in missing.items():
            enriched_items = []
            for item in items:
                enriched = dict(item)
                claim_id = item.get("claim_id")
                claim = claim_lookup.get(claim_id) if claim_id else None
                if claim is not None:
                    enriched.update(
                        {
                            "claim_type": claim.claim_type,
                            "attribution": claim.attribution,
                            "evidence": claim.evidence,
                            "timestamp": claim.timestamp,
                            "source_chunk_ids": claim.source_chunk_ids,
                        }
                    )
                topic_name = item.get("topic") or item.get("name")
                if topic_name and str(topic_name).lower() in topic_lookup:
                    topic = topic_lookup[str(topic_name).lower()]
                    enriched["topic_explanation"] = topic.explanation
                    enriched["topic_claim_ids"] = [
                        claim_item.claim_id for claim_item in topic.claims if claim_item.claim_id
                    ]
                    matching_recs = [
                        rec.model_dump()
                        for rec in topic.recommendations
                        if self._norm_match(rec.text)
                        == self._norm_match(str(item.get("text", "")))
                    ]
                    if matching_recs:
                        enriched["recommendation_details"] = matching_recs

                claim_type = str(enriched.get("claim_type", "")).lower()
                if category == "recommendations" or claim_type == "recommendation":
                    target_section = "actionable_takeaways"
                elif category in {"numerical_findings"} or claim_type in {
                    "scientific_claim",
                    "statistic",
                } or enriched.get("numerical_values"):
                    target_section = "scientific_claims"
                else:
                    target_section = "detailed_notes"
                enriched["target_section"] = target_section
                enriched_items.append(enriched)
            enriched_missing[category] = enriched_items

        user = (
            "## Current Document JSON\n"
            + document.model_dump_json(indent=2)
            + "\n\n## Missing Coverage Items\n"
            + json.dumps(enriched_missing, indent=2, ensure_ascii=False)
            + "\n\nAppend only the missing content as a JSON patch using the allowed keys. "
            "Do not repeat existing sentences. Preserve source_claim_ids and evidence details."
        )
        response = self._call_llm(
            COVERAGE_REPAIR_PROMPT,
            user,
            self.final_max_tokens,
            stage="coverage-repair",
            response_format=COVERAGE_PATCH_SCHEMA,
        )
        data = parse_json_object(response.content)
        return self._merge_coverage_patch(document, data)

    @staticmethod
    def _norm_match(text: str) -> str:
        cleaned = re.sub(
            r"\[\s*\d+(?:\.\d+)?\s*-->\s*\d+(?:\.\d+)?\s*\]",
            " ",
            text or "",
        )
        return " ".join(normalize_whitespace(cleaned).lower().split())

    def _inject_supported_coverage_fallback(
        self,
        document: FinalDocument,
        coverage_report: dict[str, Any],
        knowledge: ConsolidatedKnowledge,
        transcript: str,
    ) -> tuple[FinalDocument | None, dict[str, Any]]:
        transcript_norm = self._norm_match(transcript)
        transcript_tokens = content_tokens(transcript)
        missing = coverage_report.get("missing", {})
        if not any(missing.values()):
            return None, {"added_claims": 0, "added_recommendations": 0, "skipped": 0}

        claim_lookup = {
            claim.claim_id: claim
            for topic in knowledge.topics
            for claim in topic.claims
            if claim.claim_id
        }
        topic_lookup = {topic.name.lower(): topic for topic in knowledge.topics}

        def claim_is_supported(claim) -> bool:
            for evidence in [claim.evidence, *claim.additional_evidence]:
                ev = self._norm_match(evidence)
                if ev and ev in transcript_norm:
                    return True
            text = self._norm_match(claim.text)
            return bool(text and text in transcript_norm)

        supported_claim_ids = {
            claim_id
            for claim_id, claim in claim_lookup.items()
            if claim_is_supported(claim)
        }

        def recommendation_evidence_supported(
            recommendation: Recommendation,
            topic_name: str | None,
        ) -> bool:
            evidence = self._norm_match(recommendation.evidence)
            if evidence and evidence in transcript_norm:
                return True
            if any(
                claim_id in supported_claim_ids
                for claim_id in recommendation.source_claim_ids
            ):
                return True
            rec_text = self._norm_match(recommendation.text)
            if rec_text and rec_text in transcript_norm:
                return True
            topic = topic_lookup.get((topic_name or "").lower())
            if topic is not None:
                topic_has_support = any(
                    claim.claim_id in supported_claim_ids for claim in topic.claims
                )
                if topic_has_support:
                    tokens = content_tokens(recommendation.text)
                    if tokens and len(tokens & transcript_tokens) / len(tokens) >= 0.4:
                        return True
            return False

        merged = document.model_copy(deep=True)
        existing_norm = self._norm_match(merged.model_dump_json())
        added_claims: list[str] = []
        added_recommendations: list[str] = []
        added_other: list[str] = []
        skipped: list[str] = []

        fallback_topic = "Additional Source-Supported Details"
        fallback_note: DetailedNote | None = next(
            (
                note
                for note in merged.detailed_notes
                if note.topic.strip().lower() == fallback_topic.lower()
            ),
            None,
        )
        if fallback_note is None:
            fallback_note = DetailedNote(
                topic=fallback_topic,
                content="",
                source_claim_ids=[],
            )
            merged.detailed_notes.append(fallback_note)

        def add_fallback_detail(label: str, text: str, source_ids: list[str]) -> bool:
            nonlocal fallback_note, existing_norm
            normalized_text = self._norm_match(text)
            if not normalized_text or normalized_text in existing_norm:
                return False
            content = f"{label}: {text}"
            if fallback_note.content:
                fallback_note.content = f"{fallback_note.content} {content}"
            else:
                fallback_note.content = content
            for source_id in source_ids:
                if source_id and source_id not in fallback_note.source_claim_ids:
                    fallback_note.source_claim_ids.append(source_id)
            existing_norm_update = self._norm_match(content)
            existing_norm = f"{existing_norm} {existing_norm_update}"
            return True

        for item in missing.get("claims", []):
            claim_id = item.get("claim_id")
            claim = claim_lookup.get(claim_id)
            if claim is None or claim_id not in supported_claim_ids:
                skipped.append(str(claim_id or item.get("text", "")))
                continue
            claim_type = normalize_whitespace(claim.claim_type).lower()
            text_norm = self._norm_match(claim.text)
            if not text_norm or text_norm in existing_norm:
                skipped.append(str(claim_id))
                continue

            if claim_type == "recommendation":
                line = f"Source-supported recommendation: {claim.text}"
                if not any(
                    self._norm_match(item).endswith(text_norm)
                    for item in merged.actionable_takeaways
                ):
                    merged.actionable_takeaways.append(line)
                    added_recommendations.append(claim_id)
                    existing_norm = f"{existing_norm} {self._norm_match(line)}"
            elif claim_type in {"scientific_claim", "statistic"} or numeric_values(claim.text):
                if not any(
                    self._norm_match(existing.claim) == text_norm
                    for existing in merged.scientific_claims
                ):
                    merged.scientific_claims.append(
                        ScientificClaimOut(
                            claim=claim.text,
                            explanation="Source-supported detail preserved during coverage recovery.",
                            attribution=claim.attribution or "speaker",
                            timestamp=claim.timestamp,
                            evidence=claim.evidence,
                            source_claim_ids=[claim_id],
                        )
                    )
                    added_claims.append(claim_id)
                    existing_norm = f"{existing_norm} {text_norm}"
            else:
                label = "Source-supported detail"
                if claim.timestamp is not None:
                    label += f" (timestamp {float(claim.timestamp):.2f}s)"
                if add_fallback_detail(label, claim.text, [claim_id]):
                    added_claims.append(claim_id)

        recommendation_seq = 0
        for item in missing.get("recommendations", []):
            recommendation_text = normalize_whitespace(item.get("text", ""))
            if not recommendation_text:
                continue
            topic_name = item.get("topic")
            recommendation = None
            topic = topic_lookup.get((topic_name or "").lower())
            if topic is not None:
                for rec in topic.recommendations:
                    if self._norm_match(rec.text) == self._norm_match(recommendation_text):
                        recommendation = rec
                        break
            if recommendation is None:
                try:
                    recommendation = Recommendation.model_validate(item)
                except Exception:
                    skipped.append(recommendation_text)
                    continue

            if not recommendation_evidence_supported(recommendation, topic_name):
                skipped.append(recommendation_text)
                continue
            text_norm = self._norm_match(recommendation_text)
            if text_norm in existing_norm:
                skipped.append(recommendation_text)
                continue

            rec_type = normalize_whitespace(recommendation.recommendation_type).lower()
            if rec_type and rec_type not in {"general", "other"}:
                line = f"Source-supported recommendation ({rec_type}): {recommendation_text}"
            else:
                line = f"Source-supported recommendation: {recommendation_text}"
            merged.actionable_takeaways.append(line)
            added_recommendations.append(recommendation_text)
            existing_norm = f"{existing_norm} {self._norm_match(line)}"
            recommendation_seq += 1

        for category, label in (
            ("examples", "Source-supported example"),
            ("methods", "Source-supported method/procedure"),
            ("limitations", "Source-supported limitation"),
        ):
            for item in missing.get(category, []):
                text = normalize_whitespace(item.get("text", ""))
                if not text:
                    continue
                text_norm = self._norm_match(text)
                if not text_norm or text_norm in existing_norm:
                    continue
                topic_name = item.get("topic")
                topic = topic_lookup.get((topic_name or "").lower())
                topic_claim_ids = [
                    claim.claim_id
                    for claim in (topic.claims if topic else [])
                    if claim.claim_id in supported_claim_ids
                ]
                if not topic_claim_ids:
                    skipped.append(text)
                    continue
                tokens = content_tokens(text)
                coverage_ratio = (
                    len(tokens & transcript_tokens) / len(tokens) if tokens else 0.0
                )
                if text_norm not in transcript_norm and coverage_ratio < 0.5:
                    skipped.append(text)
                    continue
                if add_fallback_detail(label, text, topic_claim_ids):
                    added_other.append(text)

        if not (added_claims or added_recommendations or added_other):
            return None, {
                "added_claims": 0,
                "added_recommendations": 0,
                "added_other": 0,
                "skipped": len(skipped),
            }

        merged.detailed_notes = [
            note
            for note in merged.detailed_notes
            if note.content.strip() or note.source_claim_ids
        ]
        return merged, {
            "added_claims": len(added_claims),
            "added_recommendations": len(added_recommendations),
            "added_other": len(added_other),
            "skipped": len(skipped),
            "added_claim_ids": added_claims,
            "fallback_topic": fallback_topic,
        }

    def summarize(
        self,
        transcript: str,
        *,
        ocr_text: str = "",
        metadata: dict[str, Any] | None = None,
        output_dir: Path = Path("outputs"),
        stem: str = "summary",
        debug: bool = False,
        debug_dir: Path | None = None,
        validate_facts: bool = False,
    ) -> SummaryResult:
        started_total = time.monotonic()
        self._reset_metrics()

        transcript = (transcript or "").strip()
        if not transcript:
            raise ValueError("Transcript is empty.")

        output_dir = Path(output_dir)
        if debug and debug_dir is None:
            debug_dir = output_dir / "debug" / stem
        debug_dir = Path(debug_dir) if debug_dir is not None else None

        extraction_prompt_overhead = (
            self._count_tokens(EXTRACTION_SYSTEM_PROMPT) + 256
        )
        chunks = chunk_transcript_for_context(
            transcript,
            max_tokens=self.chunk_max_tokens,
            overlap_tokens=self.chunk_overlap_tokens,
            token_counter=self._get_token_counter(),
            context_tokens=self.model_context_tokens,
            extraction_max_tokens=self.extraction_max_tokens,
            prompt_reserve_tokens=extraction_prompt_overhead,
        )

        if not chunks:
            raise ValueError("Transcript produced no usable chunks.")

        self.metrics["num_chunks"] = len(chunks)
        logger.info("Transcript split into %d token-aware chunks", len(chunks))

        if debug_dir is not None:
            self._write_json(
                debug_dir / "chunks.json",
                [chunk.to_dict() for chunk in chunks],
            )

        def extraction_chat(
            system: str,
            user: str,
            max_tokens: int = 2048,
        ) -> str:
            response = self._call_llm(
                system,
                user,
                max_tokens,
                stage="extraction",
            )
            return response.content

        def on_retry(attempt: int, error_message: str) -> None:
            self.metrics["extraction_retries"] += 1
            logger.warning(
                "Extraction retry event (attempt %d): %s",
                attempt,
                error_message,
            )

        extractions: list[ChunkExtraction] = []

        for chunk in chunks:
            logger.info(
                "Extracting structured data from chunk %d/%d",
                chunk.chunk_id,
                len(chunks),
            )
            try:
                extraction = extract_chunk(
                    extraction_chat,
                    chunk,
                    metadata,
                    retries=self.extraction_retries,
                    max_tokens=self.extraction_max_tokens,
                    on_retry=on_retry,
                )
            except Exception:
                self.metrics["extraction_failures"] += 1
                raise

            self.metrics["extraction_successes"] += 1
            extractions.append(extraction)

        if debug_dir is not None:
            self._write_json(
                debug_dir / "chunk_extractions.json",
                [item.model_dump() for item in extractions],
            )

        dedup_decisions: list[dict[str, Any]] = []
        semantic_matcher = None

        if self.semantic_dedup:
            semantic_matcher = self.semantic_matcher
            if semantic_matcher is None:
                from semantic import SemanticEmbedder

                semantic_matcher = SemanticEmbedder(
                    model_name=self.embedding_model,
                    cache_path=self.embedding_cache_path,
                )

        verifier = self._verify_claim_relation if self.semantic_dedup else None

        consolidated, consolidation_stats = consolidate_extractions(
            extractions,
            semantic_matcher=semantic_matcher,
            llm_verifier=verifier,
            semantic_high_threshold=self.semantic_high_threshold,
            semantic_review_threshold=self.semantic_review_threshold,
            decisions=dedup_decisions,
        )
        self.metrics.update(consolidation_stats)
        self.metrics["semantic_dedup"] = self.semantic_dedup
        self.metrics["dedup_decisions_count"] = len(dedup_decisions)

        if debug_dir is not None:
            self._write_json(debug_dir / "dedup_decisions.json", dedup_decisions)

        transcript_for_validation = transcript
        grounding_report = validate_grounding(
            consolidated,
            transcript_for_validation,
            strict_claims=validate_facts,
        )
        self.metrics["unsupported_claims"] = grounding_report["summary"][
            "claims_unsupported"
        ]
        self.metrics["unverified_quotes"] = grounding_report["summary"][
            "quotes_unverified"
        ]

        final_knowledge = filter_verified_quotes(consolidated, grounding_report)

        if debug_dir is not None:
            self._write_json(
                debug_dir / "consolidated_facts.json",
                consolidated.model_dump(),
            )

        final_knowledge, final_system, final_user = self._validate_final_budget(
            final_knowledge,
            metadata,
            ocr_text,
        )

        final_prompt_text = (
            "SYSTEM PROMPT:\n"
            + final_system
            + "\n\nUSER PROMPT:\n"
            + final_user
        )

        if debug_dir is not None:
            self._write_text(debug_dir / "final_prompt.txt", final_prompt_text)

        logger.info("Generating final Markdown document")
        final_response, final_markdown, final_structured_used, final_document = (
            self._generate_final_markdown(
                final_system,
                final_user,
                ocr_text,
                stage="final",
            )
        )

        (
            final_document,
            raw_markdown,
            fixed_markdown,
            pre_validation,
            fixed_validation,
            markdown_quote_report,
            quality_report,
        ) = self._prepare_final_output(
            final_markdown,
            final_document,
            final_knowledge,
            metadata,
            transcript,
            ocr_text,
            is_truncated=final_response.truncated,
        )

        regeneration_attempts = 0
        while (
            regeneration_attempts < self.max_regeneration_attempts
            and (
                final_response.truncated
                or fixed_validation.errors
            )
        ):
            regeneration_attempts += 1
            self.metrics["regeneration_attempts"] += 1
            logger.warning(
                "Final Markdown had issues (%s); attempting bounded regeneration %d/%d.",
                "; ".join(fixed_validation.errors) or "truncated output",
                regeneration_attempts,
                self.max_regeneration_attempts,
            )
            correction_note = (
                "Regenerate the complete response following the structured JSON output contract."
                if self.structured_output
                else "Regenerate the complete Markdown document."
            )
            correction_user = (
                final_user
                + "\n\nYour previous output was incomplete or malformed: "
                + ("; ".join(fixed_validation.errors) or "it was truncated")
                + ".\n"
                + correction_note
                + " Include all required content, do not truncate, and do not repeat headings."
            )
            final_response, final_markdown, final_structured_used, final_document = (
                self._generate_final_markdown(
                    final_system,
                    correction_user,
                    ocr_text,
                    stage="final-regeneration",
                )
            )
            (
                final_document,
                raw_markdown,
                fixed_markdown,
                pre_validation,
                fixed_validation,
                markdown_quote_report,
                quality_report,
            ) = self._prepare_final_output(
                final_markdown,
                final_document,
                final_knowledge,
                metadata,
                transcript,
                ocr_text,
                is_truncated=final_response.truncated,
            )

        coverage_report = evaluate_coverage(
            final_document,
            fixed_markdown,
            final_knowledge,
            transcript=transcript,
        )
        coverage_repair_needed = bool(
            final_document is not None
            and not coverage_report["summary"].get("coverage_ok")
        )
        coverage_repair_attempts = 0
        coverage_repair_warnings: list[str] = []

        while (
            final_document is not None
            and not coverage_report["summary"].get("coverage_ok")
            and coverage_repair_attempts < self.coverage_repair_attempts
        ):
            coverage_repair_attempts += 1
            self.metrics["coverage_repair_attempts"] = coverage_repair_attempts
            logger.info(
                "Coverage gaps detected; attempting targeted section regeneration %d/%d.",
                coverage_repair_attempts,
                self.coverage_repair_attempts,
            )
            try:
                repaired = self._repair_coverage_gaps(
                    final_document,
                    coverage_report,
                    final_knowledge,
                    metadata,
                    ocr_text,
                )
            except Exception as exc:
                logger.warning("Targeted coverage regeneration failed: %s", exc)
                coverage_repair_warnings.append(
                    f"Coverage repair attempt failed: {exc}"
                )
                continue

            if repaired.model_dump() == final_document.model_dump():
                logger.info("Coverage repair produced no new content.")
                break

            final_document = repaired
            final_structured_used = True
            (
                final_document,
                raw_markdown,
                fixed_markdown,
                pre_validation,
                fixed_validation,
                markdown_quote_report,
                quality_report,
            ) = self._prepare_final_output(
                "",
                final_document,
                final_knowledge,
                metadata,
                transcript,
                ocr_text,
                is_truncated=False,
            )
            coverage_report = evaluate_coverage(
                final_document,
                fixed_markdown,
                final_knowledge,
                transcript=transcript,
            )

        coverage_fallback_injected = False
        coverage_fallback_info: dict[str, Any] = {}
        if final_document is not None and not coverage_report["summary"].get("coverage_ok"):
            fallback_document, fallback_info = self._inject_supported_coverage_fallback(
                final_document,
                coverage_report,
                final_knowledge,
                transcript,
            )
            coverage_fallback_info = fallback_info
            if fallback_document is not None:
                logger.info(
                    "Coverage repair fallback added source-supported claims=%s recommendations=%s other=%s.",
                    fallback_info.get("added_claims", 0),
                    fallback_info.get("added_recommendations", 0),
                    fallback_info.get("added_other", 0),
                )
                final_document = fallback_document
                final_structured_used = True
                coverage_fallback_injected = True
                (
                    final_document,
                    raw_markdown,
                    fixed_markdown,
                    pre_validation,
                    fixed_validation,
                    markdown_quote_report,
                    quality_report,
                ) = self._prepare_final_output(
                    "",
                    final_document,
                    final_knowledge,
                    metadata,
                    transcript,
                    ocr_text,
                    is_truncated=False,
                )
                coverage_report = evaluate_coverage(
                    final_document,
                    fixed_markdown,
                    final_knowledge,
                    transcript=transcript,
                )
                coverage_report["coverage_fallback"] = fallback_info
            else:
                logger.info("Coverage fallback found no additional source-supported content to inject.")

        self.metrics["coverage_fallback_injected"] = coverage_fallback_injected
        self.metrics["coverage_fallback_added_claims"] = coverage_fallback_info.get(
            "added_claims", 0
        )
        self.metrics["coverage_fallback_added_recommendations"] = coverage_fallback_info.get(
            "added_recommendations", 0
        )

        self.metrics["final_format"] = (
            "structured_json" if final_structured_used else "markdown"
        )

        coverage_path = output_dir / f"{stem}.coverage.json"
        self._write_json(coverage_path, coverage_report)

        provenance_payload = build_provenance(
            final_document,
            final_knowledge,
            metadata,
            grounding_report,
            coverage_report,
            quality_report,
        )
        provenance_path = output_dir / f"{stem}.provenance.json"
        self._write_json(provenance_path, provenance_payload)

        coverage_summary = coverage_report["summary"]
        self.metrics.update(
            {
                "coverage_ok": coverage_summary["coverage_ok"],
                "important_claims_total": coverage_summary["important_claims_total"],
                "important_claims_retained": coverage_summary["important_claims_retained"],
                "important_claims_retained_ratio": coverage_summary["important_claims_retained_ratio"],
                "recommendations_total": coverage_summary["recommendations_total"],
                "recommendations_retained": coverage_summary["recommendations_retained"],
                "recommendations_retained_ratio": coverage_summary["recommendations_retained_ratio"],
                "missing_topics": coverage_summary["topics_missing"],
                "missing_important_claims": coverage_summary["important_claims_missing"],
                "missing_numerical_findings": coverage_summary["numerical_findings_missing"],
                "missing_examples": coverage_summary["examples_missing"],
                "missing_methods": coverage_summary["methods_missing"],
                "missing_recommendations": coverage_summary["recommendations_missing"],
                "missing_limitations": coverage_summary["limitations_missing"],
                "unsupported_final_claims": coverage_summary["unsupported_final_claims"],
                "repeated_content": coverage_summary["repeated_content"],
                "coverage_path": str(coverage_path),
                "provenance_path": str(provenance_path),
            }
        )

        if debug_dir is not None:
            self._write_text(
                debug_dir / "final_llm_response.txt",
                final_response.content,
            )
            self._write_json(
                debug_dir / "final_document.json",
                final_document.model_dump()
                if final_document is not None
                else {"structured": False},
            )
            self._write_json(debug_dir / "coverage_report.json", coverage_report)
            self._write_json(debug_dir / "provenance.json", provenance_payload)

        output_path = output_dir / f"{stem}.md"
        write_markdown(fixed_markdown, output_path)

        self.metrics["provider"] = self.provider
        self.metrics["summarization_duration_s"] = round(
            time.monotonic() - started_total,
            3,
        )
        durations = self.metrics.get("llm_request_durations_s") or []
        total_duration = sum(float(item) for item in durations)
        if total_duration > 0:
            self.metrics["tokens_per_second"] = round(
                self.metrics["output_tokens_total"] / total_duration,
                3,
            )
        self.metrics.update(self._backend_metrics())

        quote_check_after, quote_check_report = sanitize_markdown_quotes(
            fixed_markdown,
            transcript,
        )
        quotes_match = quote_check_report.get("removed_count", 0) == 0
        internal_id_pattern = re.compile(r"<!--\s*claims?\s*:|\bclaim_\d+\b", re.IGNORECASE)
        no_internal_claim_ids = bool(self.include_claim_ids) or not bool(
            internal_id_pattern.search(fixed_markdown)
        )
        entities_valid = True
        if final_document is not None:
            from quality import ALLOWED_ENTITY_TYPES

            entities_valid = all(
                (item.type or "").lower() in ALLOWED_ENTITY_TYPES
                for item in final_document.people_and_resources
            )

        quality_gates = {
            "important_claims_represented": coverage_summary["important_claims_missing"] == 0,
            "important_recommendations_represented": coverage_summary["recommendations_missing"] == 0,
            "no_unsupported_claims_introduced": coverage_summary["unsupported_final_claims"] == 0,
            "no_duplicate_top_level_headings": not fixed_validation.duplicate_headings,
            "no_empty_sections": not fixed_validation.empty_sections,
            "quotes_match_transcript": quotes_match,
            "numerical_values_preserved": coverage_summary["numerical_findings_missing"] == 0,
            "entities_correctly_classified": entities_valid,
            "no_internal_claim_ids_leaked": no_internal_claim_ids,
            "coverage_repair_attempted_when_needed": (
                not coverage_repair_needed
                or coverage_repair_attempts > 0
                or coverage_fallback_injected
            ),
        }
        unresolved_gates = [name for name, passed in quality_gates.items() if not passed]
        quality_gates_passed = not unresolved_gates
        self.metrics["quality_gates_passed"] = quality_gates_passed

        validation_report = {
            "grounding": grounding_report,
            "markdown_quotes": markdown_quote_report,
            "markdown_pre_fix": pre_validation.to_dict(),
            "markdown_post_fix": fixed_validation.to_dict(),
            "final_format": self.metrics["final_format"],
            "quality": quality_report,
            "coverage": coverage_report["summary"],
            "coverage_missing": coverage_report["missing"],
            "quality_gates": quality_gates,
            "unresolved_issues": unresolved_gates,
        }

        if debug_dir is not None:
            self._write_json(
                debug_dir / "validation_report.json",
                validation_report,
            )
            self._write_json(
                debug_dir / "pipeline_metrics.json",
                self.metrics,
            )

        warnings = list(fixed_validation.warnings)
        warnings.extend(coverage_repair_warnings)
        if markdown_quote_report.get("removed_count"):
            warnings.append(
                "Removed unverified quotation(s) from the final document."
            )
        if quality_report:
            scientific_issues = quality_report.get("scientific_claims", {}).get("issues", [])
            if scientific_issues:
                warnings.append(
                    f"Qualified/flagged {len(scientific_issues)} scientific or statistical claim(s) "
                    "for stronger wording than supporting evidence."
                )
            removed_entities = quality_report.get("entities", {}).get("removed_count", 0)
            if removed_entities:
                warnings.append(
                    f"Removed {removed_entities} metadata-only, unsupported, or duplicate entity entry(ies)."
                )
        if not coverage_summary.get("coverage_ok"):
            missing_parts = []
            for key in ("topics", "claims", "numerical_findings", "examples", "methods", "recommendations", "limitations"):
                count = len(coverage_report.get("missing", {}).get(key, []))
                if count:
                    missing_parts.append(f"{key}={count}")
            warnings.append(
                "Coverage gaps remain after bounded repair: "
                + (", ".join(missing_parts) if missing_parts else "unknown")
            )
        if coverage_summary.get("unsupported_final_claims"):
            warnings.append(
                f"{coverage_summary['unsupported_final_claims']} final claim(s) flagged as "
                "unsupported or overstated in the coverage report."
            )
        if unresolved_gates:
            warnings.append(
                "Unresolved final quality gate(s): " + ", ".join(unresolved_gates)
            )
        if final_response.truncated:
            warnings.append("Final model response may be truncated.")

        return SummaryResult(
            markdown=fixed_markdown,
            model=self.model,
            output_path=output_path,
            provider=self.provider,
            metrics=dict(self.metrics),
            validation_report=validation_report,
            warnings=warnings,
            knowledge=final_knowledge.model_dump(),
            structured_document=(
                final_document.model_dump() if final_document is not None else None
            ),
            coverage_report=coverage_report,
            quality_report=quality_report,
            coverage_path=coverage_path,
            provenance_path=provenance_path,
        )


class OllamaSummarizer(BaseSummarizer):
    def __init__(
        self,
        model: str | None = None,
        prompt_path: Path = Path("prompts/summary_prompt.txt"),
        host: str | None = None,
        max_chunk_chars: int = 9000,
        chunk_overlap: int = 400,
        temperature: float = 0.2,
        **kwargs: Any,
    ):
        try:
            import ollama
        except ImportError as exc:
            raise RuntimeError(
                "The 'ollama' package is required. Run: pip install ollama"
            ) from exc

        model = model or os.getenv("OLLAMA_MODEL", "llama3.1:8b")

        super().__init__(
            model=model,
            prompt_path=prompt_path,
            max_chunk_chars=max_chunk_chars,
            chunk_overlap=chunk_overlap,
            temperature=temperature,
            **kwargs,
        )

        self.provider = "ollama"
        self._ollama = ollama
        self.client = ollama.Client(host=host) if host else ollama.Client()

    @staticmethod
    def _response_content(response: Any) -> str:
        message = getattr(response, "message", None)
        if message is not None:
            content = getattr(message, "content", None)
            if content is not None:
                return content
        try:
            return response["message"]["content"]
        except (KeyError, TypeError):
            return str(response)

    def _chat_with_meta(
        self,
        system: str,
        user: str,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        limit = max_tokens or self.final_max_tokens
        started = time.monotonic()

        try:
            response = self.client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                options={
                    "temperature": self.temperature,
                    "num_predict": limit,
                },
            )
        except Exception as exc:
            raise RuntimeError(
                f"Ollama request failed for model '{self.model}'. "
                f"Make sure Ollama is running and the model is pulled "
                f"(ollama pull {self.model}). Error: {exc}"
            ) from exc

        content = self._response_content(response)
        if not content.strip():
            raise RuntimeError("Ollama returned an empty response.")

        duration = time.monotonic() - started
        finish_reason = str(
            getattr(response, "done_reason", None)
            or getattr(response, "finish_reason", None)
            or "stop"
        )
        input_tokens = getattr(response, "prompt_eval_count", None)
        output_tokens = getattr(response, "eval_count", None)

        return LLMResponse(
            content=content.strip(),
            finish_reason=finish_reason,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            duration_s=duration,
            truncated=finish_reason.lower() in {"length", "max_tokens"},
        )


class HuggingFaceSummarizer(BaseSummarizer):
    def __init__(
        self,
        model: str | None = None,
        local_model: str | None = None,
        token: str | None = None,
        local_token: str | bool | None = None,
        provider: str | None = None,
        prefer_online: bool = True,
        prompt_path: Path = Path("prompts/summary_prompt.txt"),
        max_chunk_chars: int = 9000,
        chunk_overlap: int = 400,
        temperature: float = 0.2,
        max_new_tokens: int = 1536,
        timeout: float = 120.0,
        local_cache_dir: Path = Path("models/huggingface"),
        **kwargs: Any,
    ):
        try:
            from dotenv import load_dotenv

            load_dotenv(Path(__file__).resolve().parents[1] / ".env")
        except ImportError:
            pass

        model = model or os.getenv("HF_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
        local_model = local_model or os.getenv("HF_LOCAL_MODEL", model)
        token = (
            token
            or os.getenv("HF_TOKEN")
            or os.getenv("HUGGINGFACEHUB_API_TOKEN")
        )

        super().__init__(
            model=model,
            prompt_path=prompt_path,
            max_chunk_chars=max_chunk_chars,
            chunk_overlap=chunk_overlap,
            temperature=temperature,
            **kwargs,
        )

        self.local_model = local_model
        self.token = token
        self.local_token = (
            local_token
            if local_token is not None
            else (os.getenv("HF_LOCAL_TOKEN") or False)
        )
        self.online_provider = provider or os.getenv("HF_PROVIDER", "auto")
        self.prefer_online = prefer_online
        self.max_new_tokens = max_new_tokens
        self.timeout = timeout
        self.local_cache_dir = Path(local_cache_dir)

        self._online_client: Any = None
        self._online_checked = False
        self._use_online = False
        self._tokenizer: Any = None
        self._local_model_obj: Any = None
        self._torch: Any = None
        self._device = "cpu"
        self._token_counter_cache = None
        self._engines: dict[tuple[str, str], Any] = {}
        self._online_clients: dict[str, Any] = {}
        self._online_unsupported: set[tuple[str, str]] = set()
        self._online_fallback_reasons: dict[tuple[str, str], str] = {}
        self._last_engine: Any = None

    def _get_token_counter(self) -> Callable[[str], int]:
        if self.token_counter is not None:
            return self.token_counter

        if self._token_counter_cache is not None:
            return self._token_counter_cache

        tokenizer = self._tokenizer

        if tokenizer is None:
            try:
                from transformers import AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(
                    self.local_model,
                    cache_dir=str(self.local_cache_dir),
                    token=self.local_token,
                    local_files_only=True,
                )
            except Exception:
                tokenizer = None

        if tokenizer is not None:
            def _count(text: str) -> int:
                if not text:
                    return 0
                try:
                    return len(tokenizer.encode(text, add_special_tokens=False))
                except Exception:
                    return estimate_tokens(text)

            self._token_counter_cache = _count
            return _count

        self._token_counter_cache = estimate_tokens
        return self._token_counter_cache

    def _ensure_online_client(self) -> None:
        if self._online_checked:
            return

        self._online_checked = True

        if self.backend not in {"auto", "hf-online"}:
            logger.info(
                "Backend '%s' selected; skipping Hugging Face online endpoint.",
                self.backend,
            )
            return

        if not self.prefer_online and self.backend == "auto":
            logger.info("Online endpoint disabled; using local model.")
            return

        if not self.token:
            try:
                from huggingface_hub import get_token

                self.token = get_token()
            except Exception:
                self.token = None

        if not self.token:
            logger.warning(
                "No Hugging Face token found. Set HF_TOKEN to try the online "
                "endpoint; using local model '%s'.",
                self.local_model,
            )
            return

        try:
            from huggingface_hub import InferenceClient

            self._online_clients[self.model] = InferenceClient(
                model=self.model,
                provider=self.online_provider,
                token=self.token,
                timeout=self.timeout,
            )
            self._online_client = self._online_clients[self.model]
            self._use_online = True
        except Exception as exc:
            logger.warning(
                "Could not initialize Hugging Face online endpoint (%s). "
                "Using local model '%s'.",
                exc,
                self.local_model,
            )

    @staticmethod
    def _is_token_limit_error(exc: Exception) -> bool:
        message = str(exc).lower()
        markers = (
            "max_tokens",
            "maximum context",
            "context length",
            "too many tokens",
            "token limit",
            "max_new_tokens",
        )
        return any(marker in message for marker in markers)

    @staticmethod
    def _online_http_status(exc: Exception) -> int | None:
        for attr in ("status_code", "status"):
            value = getattr(exc, attr, None)
            if isinstance(value, int):
                return value
        response = getattr(exc, "response", None)
        if response is not None:
            value = getattr(response, "status_code", None)
            if isinstance(value, int):
                return value
        match = re.search(r"\b(?:HTTP\s*)?(400|401|402|403|404|422)\b", str(exc))
        if match:
            return int(match.group(1))
        return None

    def _classify_online_error(self, exc: Exception) -> tuple[str | None, bool]:
        message = str(exc).lower()
        status = self._online_http_status(exc)

        model_markers = (
            "model_not_supported",
            "not supported by any provider",
            "unsupported model",
            "model is not supported",
            "model not supported",
            "unknown model",
            "invalid model",
            "model not found",
        )
        if any(marker in message for marker in model_markers):
            return (
                "unsupported online model/provider combination "
                f"(status={status or 'unknown'}): {exc}",
                True,
            )

        if self._is_token_limit_error(exc):
            return None, False

        if "response_format" in message or "json_schema" in message or "structured output" in message:
            return None, False

        if status in {400, 401, 402, 403, 404, 422} or "bad request" in message:
            return (
                f"permanent online inference error (status={status or 'unknown'}): {exc}",
                status in {400, 402, 404, 422},
            )

        return None, False

    def _get_online_client(self, model_name: str) -> Any:
        if self._online_client is not None and model_name == self.model:
            return self._online_client

        if model_name in self._online_clients:
            return self._online_clients[model_name]

        from huggingface_hub import InferenceClient

        client = InferenceClient(
            model=model_name,
            provider=self.online_provider,
            token=self.token,
            timeout=self.timeout,
        )
        self._online_clients[model_name] = client
        return client

    def _format_online_response(
        self,
        response: Any,
        started: float,
    ) -> LLMResponse:
        duration = time.monotonic() - started
        choices = getattr(response, "choices", None)
        if choices is None:
            choices = response["choices"]

        first = choices[0]
        message = getattr(first, "message", None)
        if message is None:
            message = first["message"]

        content = getattr(message, "content", None)
        if content is None and isinstance(message, dict):
            content = message.get("content")

        if not content or not str(content).strip():
            raise RuntimeError("Online Hugging Face endpoint returned empty content.")

        finish_reason = str(getattr(first, "finish_reason", None) or "stop")
        usage = getattr(response, "usage", None)
        input_tokens = None
        output_tokens = None

        if usage is not None:
            input_tokens = getattr(usage, "prompt_tokens", None)
            output_tokens = getattr(usage, "completion_tokens", None)
            if input_tokens is None and isinstance(usage, dict):
                input_tokens = usage.get("prompt_tokens")
            if output_tokens is None and isinstance(usage, dict):
                output_tokens = usage.get("completion_tokens")

        return LLMResponse(
            content=str(content).strip(),
            finish_reason=finish_reason,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            duration_s=duration,
            truncated=finish_reason.lower() == "length",
        )

    def _chat_online(
        self,
        system: str,
        user: str,
        max_tokens: int,
    ) -> LLMResponse:
        model_name = getattr(self, "_active_model", None) or self.model
        cache_key = (model_name, self.online_provider)
        if cache_key in self._online_unsupported:
            reason = self._online_fallback_reasons.get(
                cache_key,
                f"known unsupported online model/provider combination: model={model_name}, provider={self.online_provider}",
            )
            logger.warning("Skipping known unsupported online request: %s", reason)
            raise PermanentOnlineError(reason)

        client = self._get_online_client(model_name)
        limit = max_tokens
        response = None
        last_error: Exception | None = None
        use_response_format = self._active_response_format is not None

        logger.info(
            "Inference: backend=hf-online model=%s provider=%s device=remote",
            model_name,
            self.online_provider,
        )

        for _ in range(4):
            started = time.monotonic()
            request_kwargs: dict[str, Any] = {
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": self.temperature,
                "max_tokens": limit,
                "model": model_name,
            }
            if use_response_format:
                request_kwargs["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "StructuredDocument",
                        "schema": self._active_response_format,
                        "strict": True,
                    },
                }
            try:
                response = client.chat_completion(**request_kwargs)
                break
            except Exception as exc:
                last_error = exc
                message = str(exc).lower()
                permanent_reason, cacheable = self._classify_online_error(exc)
                if permanent_reason is not None and cacheable:
                    self._online_unsupported.add(cache_key)
                    self._online_fallback_reasons[cache_key] = permanent_reason
                    logger.warning(
                        "Caching unsupported/permanent online model-provider combination "
                        "model=%s provider=%s: %s",
                        model_name,
                        self.online_provider,
                        permanent_reason,
                    )
                    raise PermanentOnlineError(permanent_reason) from exc
                if self._is_token_limit_error(exc) and limit > 256:
                    limit = max(256, limit // 2)
                    logger.warning(
                        "Online provider rejected max_tokens; retrying with %d.",
                        limit,
                    )
                    continue
                if use_response_format and any(
                    marker in message
                    for marker in ("response_format", "json_schema", "structured", "unsupported")
                ):
                    use_response_format = False
                    logger.info(
                        "Online provider rejected response_format; retrying without native schema constraint."
                    )
                    continue
                if permanent_reason is not None:
                    raise PermanentOnlineError(permanent_reason) from exc
                raise

        if response is None:
            raise last_error or RuntimeError("Online Hugging Face endpoint failed.")

        return self._format_online_response(response, started)

    def _local_model_name(self) -> str:
        if self.local_model and self.local_model != self.model:
            return self.local_model
        active = getattr(self, "_active_model", None)
        if active and active != self.model:
            return active
        return self.local_model

    def _get_engine(self, backend: str, model_name: str) -> Any:
        key = (backend, model_name)
        if key not in self._engines:
            from inference import create_local_engine

            self._engines[key] = create_local_engine(
                backend,
                model_name,
                cache_dir=self.local_cache_dir,
                token=self.local_token,
                device=self.device,
                precision=self.precision,
                quantization=self.quantization,
                context_tokens=self.model_context_tokens,
                cpu_threads=self.cpu_threads,
            )
        return self._engines[key]

    def _load_local_model(self) -> None:
        if self._local_model_obj is not None:
            return

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Local Hugging Face inference requires 'torch' and "
                "'transformers'. Re-run ./setup.sh or install them manually."
            ) from exc

        self.local_cache_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            "Loading local model '%s'. First run downloads model weights to %s.",
            self.local_model,
            self.local_cache_dir,
        )

        tokenizer = AutoTokenizer.from_pretrained(
            self.local_model,
            cache_dir=str(self.local_cache_dir),
            token=self.local_token,
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"

        if device == "cuda":
            dtype = (
                torch.bfloat16
                if getattr(torch.cuda, "is_bf16_supported", lambda: False)()
                else torch.float16
            )
        else:
            dtype = torch.float32

        model = AutoModelForCausalLM.from_pretrained(
            self.local_model,
            torch_dtype=dtype,
            cache_dir=str(self.local_cache_dir),
            token=self.local_token,
        ).to(device)
        model.eval()

        self._torch = torch
        self._tokenizer = tokenizer
        self._local_model_obj = model
        self._device = device
        self._token_counter_cache = None

    @staticmethod
    def _backend_response_to_llm(response: Any) -> LLMResponse:
        return LLMResponse(
            content=response.content,
            finish_reason=response.finish_reason,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            duration_s=response.duration_s,
            truncated=response.truncated,
        )

    def _chat_local(
        self,
        system: str,
        user: str,
        max_tokens: int,
    ) -> LLMResponse:
        model_name = self._local_model_name()
        engine = self._get_engine("transformers", model_name)
        self._last_engine = engine
        response = engine.generate(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=max_tokens,
            temperature=self.temperature,
            response_format=self._active_response_format,
        )
        if getattr(engine, "tokenizer", None) is not None and self._tokenizer is None:
            self._tokenizer = engine.tokenizer
            self._token_counter_cache = None
        return self._backend_response_to_llm(response)

    def _chat_local_engine(
        self,
        backend: str,
        system: str,
        user: str,
        max_tokens: int,
    ) -> LLMResponse:
        model_name = self._local_model_name()
        engine = self._get_engine(backend, model_name)
        self._last_engine = engine
        response = engine.generate(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=max_tokens,
            temperature=self.temperature,
            response_format=self._active_response_format,
        )
        return self._backend_response_to_llm(response)

    def _backend_metrics(self) -> dict[str, Any]:
        data = super()._backend_metrics()
        engine = getattr(self, "_last_engine", None)

        if engine is not None:
            if getattr(engine, "device", None):
                data["device"] = engine.device
            if getattr(engine, "precision", None):
                data["precision"] = engine.precision
            hardware = getattr(engine, "hardware", None)
            if hardware is not None:
                data["cpu_arch"] = hardware.cpu_arch
                data["cpu_name"] = hardware.cpu_name
                data["system_ram_gb"] = hardware.system_ram_gb
                data["gpu_name"] = hardware.gpu_name
                data["gpu_memory_gb"] = hardware.gpu_memory_gb
                data["device_fallback_reason"] = hardware.fallback_reason
        return data

    def _chat_with_meta(
        self,
        system: str,
        user: str,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        limit = max_tokens or self.max_new_tokens
        online_failed = False

        if self.backend == "hf-online":
            self._ensure_online_client()
            if not self._use_online:
                raise RuntimeError(
                    "hf-online backend requested but the Hugging Face online endpoint is unavailable."
                )
            response = self._chat_online(system, user, limit)
            self.provider = "huggingface-online"
            return response

        if self.backend == "auto":
            self._ensure_online_client()
            if self._use_online:
                try:
                    response = self._chat_online(system, user, limit)
                    self.provider = "huggingface-online"
                    return response
                except Exception as exc:
                    online_failed = True
                    active_model = getattr(self, "_active_model", None) or self.model
                    cache_key = (active_model, self.online_provider)
                    fallback_reason = self._online_fallback_reasons.get(
                        cache_key,
                        str(exc),
                    )
                    self.metrics["online_fallback_reason"] = fallback_reason
                    logger.warning(
                        "Online inference fallback: model=%s provider=%s reason=%s; "
                        "using configured local model=%s (no silent model-family switch).",
                        active_model,
                        self.online_provider,
                        fallback_reason,
                        self._local_model_name(),
                    )
                    self._use_online = False
                    self._online_client = None
            local_backend = self.local_backend
        else:
            local_backend = self.backend

        if local_backend == "transformers":
            response = self._chat_local(system, user, limit)
            self.provider = "huggingface-local"
        else:
            response = self._chat_local_engine(
                local_backend,
                system,
                user,
                limit,
            )
            self.provider = f"huggingface-{local_backend}"

        if online_failed:
            self.metrics["providers_fallback"] = self.metrics.get(
                "providers_fallback", 0
            ) + 1
        return response


Summarizer = HuggingFaceSummarizer
