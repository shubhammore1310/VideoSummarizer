from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from evaluate import evaluate_document  # noqa: E402


def _parse_named_paths(values: list[str] | None) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for value in values or []:
        if "=" not in value:
            raise ValueError(f"Expected NAME=PATH, got: {value}")
        name, path = value.split("=", 1)
        name = name.strip()
        if not name:
            raise ValueError(f"Missing run name in: {value}")
        parsed[name] = Path(path)
    return parsed


def _performance_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    durations = metrics.get("llm_request_durations_s") or []
    llm_time = sum(float(item) for item in durations)
    output_tokens = metrics.get("output_tokens_total")
    input_tokens = metrics.get("input_tokens_total")
    tokens_per_second = None
    if output_tokens is not None and llm_time > 0:
        tokens_per_second = round(float(output_tokens) / llm_time, 3)

    return {
        "model": metrics.get("model"),
        "backend": metrics.get("backend"),
        "device": metrics.get("device"),
        "precision": metrics.get("precision"),
        "provider": metrics.get("provider"),
        "num_chunks": metrics.get("num_chunks"),
        "llm_requests": metrics.get("llm_requests"),
        "llm_inference_time_s": round(llm_time, 3) if durations else None,
        "summarization_duration_s": metrics.get("summarization_duration_s"),
        "pipeline_total_duration_s": metrics.get("pipeline_total_duration_s"),
        "input_tokens_total": input_tokens,
        "output_tokens_total": output_tokens,
        "tokens_per_second": tokens_per_second,
        "peak_ram_mb": metrics.get("peak_ram_mb"),
        "peak_vram_mb": metrics.get("peak_vram_mb"),
        "extraction_retries": metrics.get("extraction_retries"),
        "final_structured_retries": metrics.get("final_structured_retries"),
        "final_format": metrics.get("final_format"),
        "api_or_provider_fallbacks": metrics.get("providers_fallback", 0),
        "num_chunks_metric": metrics.get("num_chunks"),
        "extracted_claims": metrics.get("extracted_claims"),
        "consolidated_claims": metrics.get("consolidated_claims"),
        "merged_duplicate_claims": metrics.get("merged_duplicate_claims"),
        "semantic_merged_claims": metrics.get("semantic_merged_claims", 0),
        "unsupported_claims": metrics.get("unsupported_claims"),
        "unverified_quotes": metrics.get("unverified_quotes"),
    }


def _format(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare multiple summarization configurations on the same transcript. "
            "Quality metrics are deterministic heuristics; performance metrics come "
            "from pipeline_metrics.json files when provided."
        )
    )
    parser.add_argument("--transcript", required=True, type=Path)
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help="Named Markdown output: NAME=PATH (repeatable).",
    )
    parser.add_argument(
        "--metrics",
        action="append",
        default=[],
        help="Optional pipeline_metrics.json for a run: NAME=PATH (repeatable).",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-md", type=Path, default=None)
    args = parser.parse_args()

    runs = _parse_named_paths(args.run)
    metrics_paths = _parse_named_paths(args.metrics)
    transcript = args.transcript.read_text(encoding="utf-8")

    results: dict[str, Any] = {}
    for name, markdown_path in runs.items():
        markdown = markdown_path.read_text(encoding="utf-8")
        metrics: dict[str, Any] = {}
        if name in metrics_paths and metrics_paths[name].exists():
            metrics = json.loads(metrics_paths[name].read_text(encoding="utf-8"))
        latency = metrics.get("summarization_duration_s")
        results[name] = {
            "markdown_path": str(markdown_path),
            "quality": evaluate_document(
                markdown,
                transcript,
                latency_s=latency,
            ),
            "performance": _performance_metrics(metrics) if metrics else {},
        }

    report = {
        "transcript": str(args.transcript),
        "runs": results,
        "note": (
            "Heuristic quality metrics are deterministic and should be reviewed manually; "
            "performance metrics are only reported when measured metrics files are supplied."
        ),
    }

    lines = [
        "# Multi-Configuration Summarization Benchmark",
        "",
        "| Metric | " + " | ".join(results.keys()) + " |",
        "|---|" + "---:|" * len(results),
    ]

    def flatten(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in data.items():
            full = f"{prefix}.{key}" if prefix else key
            if isinstance(value, dict):
                out.update(flatten(value, full))
            elif isinstance(value, list):
                out[full] = len(value)
            else:
                out[full] = value
        return out

    flat_runs = {
        name: {
            **flatten(result["quality"], "quality"),
            **flatten(result["performance"], "performance"),
        }
        for name, result in results.items()
    }
    all_keys = sorted({key for data in flat_runs.values() for key in data})

    for key in all_keys:
        values = [_format(flat_runs[name].get(key)) for name in results]
        lines.append(f"| `{key}` | " + " | ".join(values) + " |")

    lines.extend(
        [
            "",
            "Quality metrics are heuristic and deterministic; performance fields are `n/a` "
            "when no pipeline metrics file was supplied.",
            "",
        ]
    )

    markdown_report = "\n".join(lines)
    print(markdown_report)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(markdown_report, encoding="utf-8")


if __name__ == "__main__":
    main()
