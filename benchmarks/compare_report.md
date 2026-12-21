# Multi-Configuration Summarization Benchmark

| Metric | baseline | improved |
|---|---:|---:|
| `performance.api_or_provider_fallbacks` | n/a | 2 |
| `performance.backend` | n/a | n/a |
| `performance.consolidated_claims` | n/a | 2 |
| `performance.device` | n/a | n/a |
| `performance.extracted_claims` | n/a | 2 |
| `performance.extraction_retries` | n/a | 0 |
| `performance.final_format` | n/a | n/a |
| `performance.final_structured_retries` | n/a | n/a |
| `performance.input_tokens_total` | n/a | 2163 |
| `performance.llm_inference_time_s` | n/a | 161.9730 |
| `performance.llm_requests` | n/a | 2 |
| `performance.merged_duplicate_claims` | n/a | 0 |
| `performance.model` | n/a | Qwen/Qwen2.5-1.5B-Instruct |
| `performance.num_chunks` | n/a | 1 |
| `performance.num_chunks_metric` | n/a | 1 |
| `performance.output_tokens_total` | n/a | 1151 |
| `performance.peak_ram_mb` | n/a | n/a |
| `performance.peak_vram_mb` | n/a | n/a |
| `performance.pipeline_total_duration_s` | n/a | n/a |
| `performance.precision` | n/a | n/a |
| `performance.provider` | n/a | huggingface-local |
| `performance.semantic_merged_claims` | n/a | 0 |
| `performance.summarization_duration_s` | n/a | 178.2370 |
| `performance.tokens_per_second` | n/a | 7.1060 |
| `performance.unsupported_claims` | n/a | 1 |
| `performance.unverified_quotes` | n/a | 1 |
| `quality.context_preservation.markdown_content_term_count` | 156 | 216 |
| `quality.context_preservation.markdown_nonempty_lines` | 38 | 30 |
| `quality.context_preservation.source_number_count` | 13 | 13 |
| `quality.context_preservation.transcript_content_term_count` | 96 | 96 |
| `quality.context_preservation.transcript_line_count` | 10 | 10 |
| `quality.context_preservation.transcript_line_hits_ignored` | 0 | 0 |
| `quality.entity_accuracy_heuristics.capitalized_entities_found` | 16 | 23 |
| `quality.entity_accuracy_heuristics.entities_supported_by_transcript_tokens` | 8 | 7 |
| `quality.entity_accuracy_heuristics.entity_support_ratio` | 0.5000 | 0.3043 |
| `quality.entity_accuracy_heuristics.unsupported_entities` | 8 | 16 |
| `quality.factual_consistency_heuristics.key_term_coverage_ratio` | 0.7000 | 0.6000 |
| `quality.factual_consistency_heuristics.key_terms_checked` | 30 | 30 |
| `quality.factual_consistency_heuristics.numeric_support_ratio` | 1.0000 | 1.0000 |
| `quality.factual_consistency_heuristics.supported_numbers` | 1 | 2 |
| `quality.factual_consistency_heuristics.unsupported_numbers` | 0 | 0 |
| `quality.generation_latency_s` | n/a | 178.2370 |
| `quality.note` | Metrics are deterministic heuristics over the transcript and Markdown; they do not replace human review or semantic LLM judging. | Metrics are deterministic heuristics over the transcript and Markdown; they do not replace human review or semantic LLM judging. |
| `quality.quote_accuracy.quote_accuracy_ratio` | 1.0000 | 1.0000 |
| `quality.quote_accuracy.quotes_found` | 2 | 1 |
| `quality.quote_accuracy.quotes_verified_exact` | 2 | 1 |
| `quality.redundancy.duplicate_headings` | 0 | 0 |
| `quality.redundancy.duplicate_sentence_ratio` | 0.0000 | 0.0000 |
| `quality.redundancy.repeated_paragraphs` | 0 | 0 |
| `quality.structure.duplicate_headings` | 0 | 0 |
| `quality.structure.empty_sections` | 1 | 0 |
| `quality.structure.errors` | 1 | 0 |
| `quality.structure.malformed_headings` | 0 | 0 |
| `quality.structure.missing_sections` | 2 | 0 |
| `quality.structure.truncated` | False | False |
| `quality.structure.unclosed_code_fences` | False | False |
| `quality.structure.valid_after_validation` | False | True |
| `quality.structure.warnings` | 2 | 0 |

Quality metrics are heuristic and deterministic; performance fields are `n/a` when no pipeline metrics file was supplied.
