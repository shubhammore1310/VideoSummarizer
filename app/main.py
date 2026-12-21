from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import load_dotenv

from pipeline import process_video

load_dotenv(Path(__file__).resolve().parents[1] / ".env")


DEFAULT_URL = "https://www.instagram.com/reel/DaqTGVpqHOx"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download a video, transcribe it, and generate Markdown notes."
    )

    parser.add_argument(
        "url",
        nargs="?",
        default=DEFAULT_URL,
    )

    parser.add_argument(
        "-q",
        "--quality",
        default="360p",
        choices=["360p", "480p", "720p", "best", "worst"],
    )

    parser.add_argument(
        "-m",
        "--model",
        default=None,
        help="Hugging Face model ID (default: HF_MODEL env or Qwen/Qwen2.5-1.5B-Instruct).",
    )

    parser.add_argument(
        "--local-model",
        default=None,
        help="Local fallback model ID (default: HF_LOCAL_MODEL env or the main model).",
    )

    parser.add_argument(
        "--local-only",
        action="store_true",
        help="Skip the Hugging Face online endpoint and run locally.",
    )

    parser.add_argument(
        "--whisper-model",
        default="small",
    )

    parser.add_argument(
        "-d",
        "--downloads-dir",
        default="downloads",
    )

    parser.add_argument(
        "-o",
        "--outputs-dir",
        default="outputs",
    )

    parser.add_argument(
        "--prompt",
        default="prompts/summary_prompt.txt",
    )

    parser.add_argument(
        "--keep-media",
        action="store_true",
        help="Keep downloaded video/audio after the Markdown notes are generated.",
    )

    parser.add_argument(
        "--debug-summaries",
        action="store_true",
        help="Preserve intermediate summarization artifacts under outputs/debug/<stem>/.",
    )

    parser.add_argument(
        "--validate-facts",
        action="store_true",
        help="Run stricter claim-to-evidence grounding validation.",
    )

    parser.add_argument(
        "--chunk-max-tokens",
        type=int,
        default=None,
        help="Maximum tokens per transcript chunk (default: CHUNK_MAX_TOKENS or 2500).",
    )

    parser.add_argument(
        "--chunk-overlap-tokens",
        type=int,
        default=None,
        help="Overlap tokens between chunks (default: CHUNK_OVERLAP_TOKENS or 150).",
    )

    parser.add_argument(
        "--context-tokens",
        type=int,
        default=None,
        help="Model context window in tokens (default: MODEL_CONTEXT_TOKENS or 32768).",
    )

    parser.add_argument(
        "--cookies-from-browser",
        default=None,
        metavar="BROWSER[+KEYRING][:PROFILE][::CONTAINER]",
        help="Load YouTube/platform cookies from a browser for authenticated downloads.",
    )

    parser.add_argument(
        "--cookies",
        default=None,
        metavar="FILE",
        help="Netscape-format cookie file for authenticated downloads.",
    )

    parser.add_argument(
        "--semantic-dedup",
        dest="semantic_dedup",
        action="store_true",
        default=None,
        help="Enable hybrid semantic deduplication (default: off).",
    )

    parser.add_argument(
        "--no-semantic-dedup",
        dest="semantic_dedup",
        action="store_false",
        help="Disable hybrid semantic deduplication.",
    )

    parser.add_argument(
        "--backend",
        default=None,
        choices=["auto", "transformers", "vllm", "llamacpp", "hf-online"],
        help="Inference backend (default: auto; env INFERENCE_BACKEND).",
    )

    parser.add_argument(
        "--local-backend",
        default=None,
        choices=["transformers", "vllm", "llamacpp"],
        help="Local backend used when --backend auto falls back locally (default: transformers).",
    )

    parser.add_argument(
        "--device",
        default=None,
        choices=["auto", "cpu", "cuda"],
        help="Inference device (default: auto).",
    )

    parser.add_argument(
        "--precision",
        default=None,
        choices=["auto", "fp32", "fp16", "bf16"],
        help="Model precision (default: auto).",
    )

    parser.add_argument(
        "--quantization",
        default=None,
        choices=["none", "4bit", "8bit"],
        help="Optional local quantization (requires compatible hardware/packages).",
    )

    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=None,
        help="Optional CPU thread count for local inference.",
    )

    parser.add_argument(
        "--extraction-model",
        default=None,
        help="Optional model override for chunk extraction (env EXTRACTION_MODEL).",
    )

    parser.add_argument(
        "--consolidation-model",
        default=None,
        help="Optional model override for consolidation (env CONSOLIDATION_MODEL).",
    )

    parser.add_argument(
        "--final-model",
        default=None,
        help="Optional model override for final synthesis (env FINAL_MODEL).",
    )

    parser.add_argument(
        "--factcheck-model",
        default=None,
        help="Optional model override for optional fact-check classification (env FACTCHECK_MODEL).",
    )

    parser.add_argument(
        "--summary-depth",
        default=None,
        choices=["concise", "standard", "detailed"],
        help="Presentation depth for final notes (default: standard; env SUMMARY_DEPTH).",
    )

    parser.add_argument(
        "--include-claim-ids",
        action="store_true",
        default=None,
        help="Explicit debugging option: include internal claim IDs as HTML comments in final Markdown.",
    )

    parser.add_argument(
        "--coverage-repair-attempts",
        type=int,
        default=None,
        help="Bounded targeted section regeneration attempts for missing coverage (default: 1).",
    )

    parser.add_argument(
        "--fact-check",
        action="store_true",
        help="Enable optional external fact-checking of verifiable claims.",
    )

    parser.add_argument(
        "--factcheck-sources",
        default=None,
        help="Comma-separated fact-check sources (pubmed,crossref,openalex,semantic_scholar).",
    )

    args = parser.parse_args()

    if args.cookies_from_browser and args.cookies_from_browser.strip().lower().startswith(
        ("http://", "https://")
    ):
        parser.error(
            "--cookies-from-browser expects a browser name, not a URL. "
            "Correct usage: python app/main.py --cookies-from-browser chrome <URL>"
        )

    result = process_video(
        args.url,
        quality=args.quality,
        model=args.model,
        local_model=args.local_model,
        prefer_online=not args.local_only,
        whisper_model=args.whisper_model,
        downloads_dir=Path(args.downloads_dir),
        outputs_dir=Path(args.outputs_dir),
        prompt_path=Path(args.prompt),
        cleanup_media=not args.keep_media,
        debug_summaries=args.debug_summaries,
        validate_facts=args.validate_facts,
        chunk_max_tokens=args.chunk_max_tokens,
        chunk_overlap_tokens=args.chunk_overlap_tokens,
        model_context_tokens=args.context_tokens,
        semantic_dedup=args.semantic_dedup,
        backend=args.backend,
        local_backend=args.local_backend,
        inference_device=args.device,
        precision=args.precision,
        quantization=args.quantization,
        cpu_threads=args.cpu_threads,
        extraction_model=args.extraction_model,
        consolidation_model=args.consolidation_model,
        final_model=args.final_model,
        factcheck_model=args.factcheck_model,
        fact_check=args.fact_check,
        factcheck_sources=(
            tuple(
                item.strip()
                for item in args.factcheck_sources.split(",")
                if item.strip()
            )
            if args.factcheck_sources
            else None
        ),
        summary_depth=args.summary_depth,
        include_claim_ids=args.include_claim_ids,
        coverage_repair_attempts=args.coverage_repair_attempts,
        cookies_from_browser=args.cookies_from_browser,
        cookies=args.cookies,
    )

    print(f"Title     : {result.media.title}")
    print(f"Language  : {result.transcript.language}")
    print(f"Transcript: {result.transcript.transcript_path}")
    print(f"Model     : {result.summary.model} ({result.summary.provider})")
    print(f"Notes     : {result.summary.output_path}")
    if result.summary.coverage_path:
        print(f"Coverage  : {result.summary.coverage_path}")
    if result.summary.provenance_path:
        print(f"Provenance: {result.summary.provenance_path}")
    if result.summary.metrics.get("factcheck_file"):
        print(f"FactCheck : {result.summary.metrics['factcheck_file']}")
    if result.summary.validation_report:
        gates = result.summary.validation_report.get("quality_gates", {})
        if gates:
            unresolved = result.summary.validation_report.get("unresolved_issues", [])
            status = "passed" if not unresolved else f"{len(unresolved)} unresolved gate(s)"
            print(f"Quality   : {status}")
    if result.summary.warnings:
        for warning in result.summary.warnings:
            print(f"Warning   : {warning}")


if __name__ == "__main__":
    main()
