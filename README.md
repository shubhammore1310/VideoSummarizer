# VideoSummarizer

Turn a YouTube or Instagram video URL into a structured, source-grounded
Markdown knowledge document. The pipeline downloads the video, extracts audio,
transcribes it with faster-whisper, extracts structured knowledge with a
Hugging Face LLM (online endpoint first, local fallback), consolidates it, and
generates a validated Markdown document.

## Setup

```bash
./setup.sh
source venv/bin/activate
```

`setup.sh` creates a Python 3.11+ virtual environment, installs dependencies
(including CPU PyTorch for local fallback), checks `ffmpeg`, and installs Deno
for yt-dlp YouTube extraction when needed.

Optional `.env` entries:

```bash
HF_TOKEN=hf_...
HF_MODEL=Qwen/Qwen2.5-1.5B-Instruct
HF_LOCAL_MODEL=Qwen/Qwen2.5-1.5B-Instruct
```

## Usage

```bash
python app/main.py "https://www.youtube.com/watch?v=..."
```

Useful flags:

```bash
python app/main.py URL \
  --quality 360p \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --local-model Qwen/Qwen2.5-1.5B-Instruct \
  --local-only \
  --whisper-model small \
  --downloads-dir downloads \
  --outputs-dir outputs \
  --prompt prompts/summary_prompt.txt \
  --debug-summaries \
  --validate-facts \
  --chunk-max-tokens 2500 \
  --chunk-overlap-tokens 150 \
  --context-tokens 32768 \
  --keep-media \
  --cookies-from-browser chrome \
  --cookies /path/to/cookies.txt
```

Existing behavior is preserved: download caching, download resume/reuse,
optional media cleanup after success (`--keep-media` keeps it), audio
extraction caching, transcript reuse, online-to-local model fallback, custom
summary prompts, and optional OCR input via `process_video(ocr_text=...)`.
OCR frame extraction itself is not implemented automatically.

## Pipeline

```text
URL
 └─> downloader.py       yt-dlp download, cached by sha256(url)[:16], Deno JS challenge support
      └─> audio.py       ffmpeg → 16 kHz mono WAV, reused if present
           └─> transcriber.py  faster-whisper → outputs/<stem>.txt with timestamps
                └─> summarizer.py
                     ├─ chunking.py       token-aware timestamped chunks
                     ├─ extraction.py     structured JSON extraction + validation/retries
                     ├─ consolidation.py  deterministic dedup/entity normalization
                     ├─ grounding.py      evidence/quote/number validation
                     ├─ markdown.py       quality validation + safe fixes
                     └─ outputs/<stem>.md
```

### Summarization stages

1. **Token-aware chunking** (`app/chunking.py`)
   - Preserves `[start --> end]` transcript timestamps.
   - Splits on paragraph/sentence boundaries when possible, never splitting
     sentences unless a single sentence exceeds the token budget.
   - Uses the local model tokenizer when available (cached tokenizer) and a
     conservative character-based estimate otherwise.
   - Configurable via `CHUNK_MAX_TOKENS` (default 2500),
     `CHUNK_OVERLAP_TOKENS` (default 150), and validated/clamped against
     `MODEL_CONTEXT_TOKENS`.
   - Each chunk contains chunk ID, start/end timestamp, text, and token count.
2. **Structured extraction** (`app/extraction.py`, `app/schemas.py`)
   - Each chunk produces validated JSON via Pydantic:
     topics, claims, evidence excerpts, timestamps, attribution, claim type,
     quotations, people, resources, and URLs.
   - Malformed or incomplete JSON is retried with bounded corrective prompts;
     failures are not silently accepted.
   - Numbers, names, and technical terms are preserved; unverified names are
     not auto-corrected.
3. **Deterministic consolidation** (`app/consolidation.py`)
   - Groups related topics, merges duplicate claims/quotes/entities/URLs, and
     preserves evidence, timestamps, and source chunk IDs.
   - Numerically conflicting claims are kept separate rather than merged.
   - Entity normalization only merges names supported by matching normalized
     identity (for example title/case variants).
4. **Grounding validation** (`app/grounding.py`)
   - Checks claim evidence against the transcript, verifies numerical values
     against evidence, verifies exact quotations, and reports potential
     contradictory numerical claims.
   - Unverified quotations are excluded from the final prompt.
   - `--validate-facts` enables stricter claim-to-evidence lexical validation.
   - Claims are flagged, not silently deleted, based on uncertain checks.
5. **Final document generation**
   - Uses `prompts/summary_prompt.txt` with consolidated structured knowledge
     (JSON), metadata, and OCR only when provided.
   - Token-budget checks prevent oversized prompts; oversized knowledge is
     compacted/partitioned without silently dropping unique transcript content.
6. **Markdown validation and fixing** (`app/markdown.py`)
   - Detects duplicate headings, empty sections, incomplete/malformed headings,
     repeated paragraphs, unclosed code fences, unexpected truncation, missing
     required sections, and OCR sections without OCR input.
   - Safely fixes formatting issues and merges duplicate top-level sections;
     bounded regeneration is attempted for truncated/malformed final output.

## Configuration

| Variable | Default | Purpose |
|---|---:|---|
| `CHUNK_MAX_TOKENS` | `2500` | Target input tokens per transcript chunk |
| `CHUNK_OVERLAP_TOKENS` | `150` | Overlap tokens between chunks |
| `EXTRACTION_MAX_TOKENS` | `2048` | Max output tokens per chunk extraction |
| `CONSOLIDATION_MAX_TOKENS` | `3072` | Max output tokens for knowledge compaction |
| `FINAL_MAX_TOKENS` | `4096` | Max output tokens for final Markdown |
| `MODEL_CONTEXT_TOKENS` | `32768` | Context window used for budget validation |
| `EXTRACTION_RETRIES` | `2` | Corrective retries for invalid extraction JSON |
| `HF_MODEL` | `Qwen/Qwen2.5-1.5B-Instruct` | Online/local model ID |
| `HF_LOCAL_MODEL` | same as `HF_MODEL` | Local fallback model ID |
| `HF_PROVIDER` | `auto` | Hugging Face inference provider |
| `HF_TOKEN` | unset | Token for Hugging Face online endpoint |
| `HF_LOCAL_TOKEN` | unset | Optional token for gated local model downloads |
| `OLLAMA_MODEL` | `llama3.1:8b` | Optional OllamaSummarizer model |

## Debug artifacts

Pass `--debug-summaries` to preserve intermediate files under
`outputs/debug/<video_stem>/`:

- `chunks.json`
- `chunk_extractions.json`
- `consolidated_facts.json`
- `final_prompt.txt`
- `final_llm_response.txt`
- `validation_report.json`
- `pipeline_metrics.json`

Metrics include chunk count, extraction success/failure/retries, token totals,
request durations, duplicate merge counts, unsupported claims, unverified
quotes, model/provider, and total pipeline duration. Credentials are never
written to debug files.

## Tests

```bash
source venv/bin/activate
pytest -q
```

Tests use mocked LLM responses and do not download models. Coverage includes
chunking, structured extraction retries/validation, deterministic
consolidation, grounding, Markdown validation/fixes, pipeline caching/debug
output, online/local fallback behavior, custom prompts, and CLI compatibility.

## Benchmarking

`benchmarks/evaluate.py` compares baseline and improved Markdown outputs from
the same transcript using transparent deterministic heuristics:

```bash
python benchmarks/evaluate.py \
  --transcript benchmarks/example_transcript.txt \
  --baseline examples/baseline_example.md \
  --candidate examples/improved_example.md \
  --output-json benchmarks/report.json \
  --output-md benchmarks/report.md
```

Metrics cover Markdown structure, duplicate/repeated content, numeric support
against the transcript, key-term coverage, exact quote verification, entity
support heuristics, and optional latency. These are heuristics for manual
review, not semantic fact-checking scores.

## Known limitations

- OCR frame extraction is not implemented; OCR text can be supplied
  programmatically.
- Deterministic semantic deduplication is conservative lexical matching; it
  avoids merging materially different/numerically conflicting claims but may
  keep some paraphrases separate. No embedding model is downloaded.
- Grounding validates faithfulness to the transcript, not external scientific
  truth.
- Online Hugging Face model availability and context limits depend on the
  selected provider/token; failures fall back to the local model.
- Local CPU inference is slower; larger models and longer videos take
  significantly longer unless a GPU or hosted endpoint is available.

## Extended capabilities (structured output, semantic dedup, backends, fact-check)

### Structured final document

The final synthesis step asks the LLM for a validated JSON `FinalDocument`
schema (`app/schemas.py`), then `app/markdown.py::render_final_document()`
renders Markdown deterministically. The renderer writes every heading once,
omits empty optional sections, preserves claim IDs as HTML comments for
traceability, and removes unverified quotations (checked against the transcript).
Invalid/missing JSON is retried with bounded corrective prompts; if a legacy
Markdown-only model or custom prompt is used, the pipeline preserves the
existing Markdown path and reports the fallback in metrics/warnings.

Custom `--prompt` files remain supported. By default the structured schema is
requested only for the built-in `prompts/summary_prompt.txt`; custom prompts use
the legacy Markdown path unless their output happens to be valid structured JSON.

### Hybrid semantic deduplication

- `--semantic-dedup` / `--no-semantic-dedup` (default: off for backward compatibility; env `SEMANTIC_DEDUP=true`).
- Stages: exact normalized matching -> lexical similarity -> optional sentence embeddings (`sentence-transformers/all-MiniLM-L6-v2`, lazy-loaded) -> conflict detection -> optional LLM verification of ambiguous candidates -> evidence-preserving merge.
- Conflict checks block merging for different numbers, units/measurements, dates, negation, qualifiers (e.g. "at least" vs "no more than"), opposite directions/recommendations, and different named entities.
- Embeddings are batched and cached in memory and `models/embedding_cache.json` (override with `EMBEDDING_CACHE_PATH`). If embeddings fail/unavailable, dedup falls back to lexical matching and logs a warning.
- Thresholds: `SEMANTIC_HIGH_THRESHOLD=0.92`, `SEMANTIC_REVIEW_THRESHOLD=0.80` (`--semantic-dedup` uses LLM verification for review-band candidates).
- Install optional dependency: `pip install -r requirements-optional.txt`.

### Hardware detection and inference backends

- `--backend auto|transformers|vllm|llamacpp|hf-online` (default `auto`; env `INFERENCE_BACKEND`).
- `--local-backend transformers|vllm|llamacpp` (default `transformers`; env `LOCAL_BACKEND`). Explicit `--backend transformers|vllm|llamacpp` wins over `--local-backend`.
- `--device auto|cpu|cuda` (default `auto`; env `DEVICE`), `--precision auto|fp32|fp16|bf16` (env `DTYPE`), `--quantization none|4bit|8bit` (CUDA only), `--cpu-threads N` (env `CPU_THREADS`).
- `auto` preserves online-first behavior; if online fails it falls back to the configured local backend with logged reason. Explicit `--backend hf-online` never silently falls back to local.
- `auto` device selects CUDA when available, otherwise CPU with a logged fallback reason; explicit `--device cuda` raises if CUDA is unavailable. Precision resolution prefers BF16 on supported CUDA, FP16 otherwise, FP32 on CPU.
- Optional backends are lazy imports: vLLM requires `vllm` on CUDA; llama.cpp requires `llama-cpp-python` and `LLAMA_CPP_MODEL_PATH` pointing to a GGUF file; Transformers quantization requires bitsandbytes on CUDA. Missing optional backends raise clear errors rather than downloading/switching models.
- `--device` in the pipeline is passed to summarization inference; existing transcription device remains configurable via `process_video(device=...)`.

### Stage-specific models and token settings

Environment variables (all optional; default to `HF_MODEL`/`Qwen/Qwen2.5-1.5B-Instruct`):
- `EXTRACTION_MODEL`, `CONSOLIDATION_MODEL`, `FINAL_MODEL`, `FACTCHECK_MODEL`
- `EXTRACTION_MAX_TOKENS=2048`, `CONSOLIDATION_MAX_TOKENS=3072`, `FINAL_MAX_TOKENS=4096`
- `FINAL_STRUCTURED_RETRIES=1`

### Optional external fact-checking

- `--fact-check` (default off), `--factcheck-sources pubmed,crossref,openalex,semantic_scholar`.
- Produces `outputs/<stem>.factcheck.json` with statuses `SUPPORTED`, `CONTRADICTED`, `MIXED`, `UNVERIFIED`, `NOT_APPLICABLE`, retrieved source metadata (title, URL, DOI/PMID, publication date, authors, abstract snippet), rationales, and provider errors.
- Research results are cached in `models/factcheck_cache.json` (`FACTCHECK_CACHE_PATH`); API failures/rate limits are recorded and never fabricate references. Without an LLM verifier, retrieved sources are reported as `UNVERIFIED` for manual review rather than assuming title relevance proves a claim.
- When enabled, a `## External Fact-Check` section is appended to the Markdown while preserving speaker claims unchanged; external verification is separate from transcript grounding.

### Debug artifacts

In addition to existing debug files, debug mode writes `final_document.json` and `dedup_decisions.json`, and metrics include backend/device/precision, stage models, peak RAM/VRAM, token counts, tokens/second, semantic merge counts, retries, and fallbacks.

### Multi-configuration benchmarking

`benchmarks/compare_runs.py` compares multiple Markdown outputs from the same transcript and optionally ingests `pipeline_metrics.json` files for latency/token/backend metrics:

```bash
python benchmarks/compare_runs.py \
  --transcript benchmarks/example_transcript.txt \
  --run baseline=examples/baseline_example.md \
  --run improved=examples/improved_example.md \
  --metrics improved=examples/debug_improved/pipeline_metrics.json \
  --output-json benchmarks/compare_report.json \
  --output-md benchmarks/compare_report.md
```

No benchmark numbers are fabricated; missing metrics are reported as `n/a`.


## Coverage, depth, entity, quotation, and provenance controls

- `--summary-depth concise|standard|detailed` (default `standard`; env `SUMMARY_DEPTH`) controls presentation depth without fabricating content.
- Final structured output now tracks coverage gaps against consolidated structured knowledge: missing topics, important claims, numerical findings, examples, methods, recommendations, and limitations.
- Missing coverage triggers bounded targeted section regeneration (`--coverage-repair-attempts`, default `1`; env `COVERAGE_REPAIR_ATTEMPTS`) for structured documents.
- Deterministic quality checks remove exact repeated sentences across Executive Summary / Key Insights / Detailed Notes / Final Takeaways while keeping unique detailed content.
- Scientific claims preserve attribution, qualifications, study/context details, limitations, timestamps, and evidence; overstatement checks flag/qualify stronger wording than supporting evidence.
- Video metadata (uploader/channel/title/URL/duration) is separated from transcript entities. Uploader/channel metadata is not treated as a person unless independently supported by transcript extraction; entity types are validated/normalized.
- Quotes retain exact transcript verification and timestamps; unsupported speaker names (including uploader/channel metadata) become `Speaker (timestamp ...)`.
- Internal claim IDs are hidden from reader-facing Markdown by default. Use explicit `--include-claim-ids` to render `<!-- claims: ... -->` comments.
- Traceability is always written to `outputs/<stem>.provenance.json`; coverage metrics/report are written to `outputs/<stem>.coverage.json`.
- Debug directories additionally include `coverage_report.json` and `provenance.json`.


## Reliability improvements (latest)

- Online Hugging Face requests now detect unsupported model/provider combinations and cache them for the current execution; permanent HTTP 400/model-not-supported errors are not retried and fall back once to the configured local model with an exact logged reason.
- Recommendations use a structured `Recommendation` model (`text`, `recommendation_type`, optional context/evidence/timestamp/source IDs) while legacy string recommendations remain accepted and normalized; consolidation/coverage/Markdown preserve recommendation types.
- Coverage repair includes target-section hints and, if targeted LLM regeneration fails or makes no changes, injects only transcript-supported uncovered claims/recommendations/details into clearly labeled fallback content with internal source claim IDs preserved.
- Final quality gates validate claim/recommendation coverage, unsupported claims, headings, empty sections, quote matching, numerical findings, entity categories, leak of internal IDs, and whether repair was attempted; unresolved gates are written to the validation report and shown as warnings.
- Depth instructions are strengthened for `concise`, `standard`, and `detailed`, with detailed mode prioritizing coverage and explanatory depth over brevity.
- Verification helper: `benchmarks/verify_video.py` compares baseline/improved Markdown and coverage/provenance artifacts for the cached transcript workflow.
