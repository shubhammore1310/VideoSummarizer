# Known Limitations

## Downloading and YouTube access

- **YouTube bot/sign-in checks:** Some videos fail with `Sign in to confirm you're not a bot` and require cookies. `--cookies-from-browser` and `--cookies` are supported, but browser profiles/keyrings may be inaccessible, cookies may be expired, or YouTube may still reject automated requests. Deno/JS-runtime support and format fallback fix format/JS-challenge failures, but cannot guarantee access without valid authenticated cookies.
- YouTube may also return incomplete initial data, missing formats, or temporary extraction failures when its player/client responses change; updating `yt-dlp` may be required.
- Instagram and other platforms may require login cookies, may rate-limit requests, or may change their page structure.
- Download caching reuses `<hash>.mp4` + metadata JSON, but partial/interrupted downloads may require retrying or deleting the incomplete file.
- Download cleanup runs only after the Markdown document is successfully generated; `--keep-media` retains files intentionally.

## OCR

- OCR frame extraction is not implemented. OCR text can only be supplied programmatically via `process_video(ocr_text=...)`, and OCR improvements are out of scope.

## Summarization and model quality

- Local CPU inference is typically much slower than GPU or hosted inference; large models and long transcripts can take a long time.
- The default local model (`Qwen/Qwen2.5-1.5B-Instruct`) may ignore formatting instructions, produce incomplete content, or fail to emit valid structured JSON. Retries, deterministic rendering, validation, and legacy Markdown fallback mitigate but do not eliminate this.
- Online Hugging Face inference depends on token validity, provider availability, model support, credits/quotas, and provider context/token limits. Failures fall back to local inference in `auto` mode; explicit `--backend hf-online` does not silently fall back.
- Stage-specific models and larger models improve quality only when configured and when hardware/resources permit.

## Deduplication and consolidation

- Semantic deduplication requires the optional `sentence-transformers` package and `all-MiniLM-L6-v2` model. If unavailable or embedding fails, the pipeline falls back to conservative lexical matching.
- Lexical deduplication can leave semantically equivalent paraphrases separate and may require manual review.
- Conflict checks are rule-based heuristics (numbers, units, dates, negation, qualifiers, direction, entities) and can miss subtle contradictions or over-conservatively keep near-duplicates.
- LLM-assisted semantic verification is only as reliable as the configured model; uncertain/ambiguous pairs may remain separate rather than being merged.
- Embedding and fact-check caches can grow over time and may need manual clearing if model configurations change.

## Grounding and validation

- Transcript grounding verifies faithfulness to the supplied transcript/evidence, not external scientific truth.
- Extraction and grounding are heuristic/LLM-assisted; evidence checks can flag valid paraphrases as unsupported or miss subtle meaning changes.
- Unverified quotations are removed from the final document, but LLM-generated claims still require human review.
- Deterministic Markdown validation detects/fixes common formatting issues, but cannot guarantee semantic quality or completeness.
- Prompt/model changes can yield different extraction/consolidation results; exact outputs are not guaranteed to be bit-for-bit reproducible across model versions/providers.

## External fact-checking

- `--fact-check` is optional and disabled by default.
- External APIs (PubMed, Crossref, OpenAlex, Semantic Scholar) may be unavailable, rate-limited, slow, or return incomplete metadata.
- External verification does not rewrite the speaker's claims and does not prove or disprove claims by itself. Without an LLM verifier, retrieved sources are reported as `UNVERIFIED` for manual review.
- Cached research results are keyed by provider/query; stale cache entries may need manual refresh.
- No fabricated citations, URLs, DOIs, or PMIDs are generated; only actually retrieved source metadata is reported.

## Inference backends and hardware

- Optional backends (`vllm`, `llama.cpp`, `bitsandbytes` quantization) require separate installation and compatible hardware. Missing dependencies raise explicit errors or fall back per documented behavior.
- vLLM requires a CUDA GPU; llama.cpp requires a GGUF model path via `LLAMA_CPP_MODEL_PATH`; quantized Transformers inference is currently CUDA-only.
- `--device auto` uses CUDA when detected and otherwise CPU; explicit `--device cuda` fails when CUDA is unavailable.
- Peak VRAM reporting depends on PyTorch CUDA support; CPU-only environments report `n/a`/zero values.
- Model/tokenizer loading can consume significant disk, RAM, and VRAM; first run may download weights into `models/huggingface`.

## Benchmarking

- Benchmark quality metrics in `benchmarks/evaluate.py` and `benchmarks/compare_runs.py` are deterministic heuristics over Markdown and transcript text; they are not semantic or factual ground truth.
- Latency/token/backend metrics are only reported when measured `pipeline_metrics.json` files are supplied; missing metrics are reported as `n/a`.
- The included example outputs were generated with the local model on a small test transcript; results on longer videos or different models may differ substantially.
- ASR and summarization evaluation are separate; transcript quality depends on faster-whisper model, audio quality, language, and timing.


## Coverage, depth, and quality controls

- Coverage checks use evidence-linked claim IDs and exact text matching where possible; lexical heuristics are reported separately as potentially covered and are not proof of semantic coverage.
- Targeted coverage repair depends on the configured LLM and may leave gaps after bounded retries; remaining gaps are reported in `coverage.json` and warnings.
- Cross-section repetition auto-removal is exact-sentence based; near-duplicate semantic repetition is reported for review rather than silently deleted.
- Entity filtering and speaker attribution validation are conservative and may omit valid entities/speaker names not present in structured transcript extraction.
- Scientific overstatement checks are heuristic keyword/evidence checks; they flag and qualify potentially stronger wording but do not constitute medical or scientific verification.
- Coverage and provenance files add disk output; debug mode also stores coverage/provenance copies.


## Latest reliability limitations

- Unsupported online model/provider caching is scoped to the current process/execution; new processes will re-check once.
- Recommendation support validation in the deterministic coverage fallback is conservative and may require evidence/topic support; uncovered unsupported content is not injected.
- Quality-gate pass/fail is based on deterministic checks; unresolved issues are saved and warned but do not block writing the document.
- Detailed-mode quality depends on the configured LLM; prompts encourage depth, examples, numbers, and qualifications, but cannot guarantee model compliance.
- Cached verification requires the cached transcript file; if it is missing, the verification script reports `n/a` rather than fabricating results.
