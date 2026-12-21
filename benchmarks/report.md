# Summarization Benchmark Report

| Metric | Baseline | Candidate |
|---|---:|---:|
| `context_preservation.markdown_content_term_count` | 156 | 216 |
| `context_preservation.markdown_nonempty_lines` | 38 | 30 |
| `context_preservation.source_number_count` | 13 | 13 |
| `context_preservation.transcript_content_term_count` | 96 | 96 |
| `context_preservation.transcript_line_count` | 10 | 10 |
| `context_preservation.transcript_line_hits_ignored` | 0 | 0 |
| `entity_accuracy_heuristics.capitalized_entities_found` | 16 | 23 |
| `entity_accuracy_heuristics.entities_supported_by_transcript_tokens` | 8 | 7 |
| `entity_accuracy_heuristics.entity_support_ratio` | 0.5000 | 0.3043 |
| `entity_accuracy_heuristics.unsupported_entities` | 8 | 16 |
| `factual_consistency_heuristics.key_term_coverage_ratio` | 0.6333 | 0.4667 |
| `factual_consistency_heuristics.key_terms_checked` | 30 | 30 |
| `factual_consistency_heuristics.numeric_support_ratio` | 1.0000 | 1.0000 |
| `factual_consistency_heuristics.supported_numbers` | 1 | 2 |
| `factual_consistency_heuristics.unsupported_numbers` | 0 | 0 |
| `generation_latency_s` | 85.2000 | 178.2400 |
| `note` | Metrics are deterministic heuristics over the transcript and Markdown; they do not replace human review or semantic LLM judging. | Metrics are deterministic heuristics over the transcript and Markdown; they do not replace human review or semantic LLM judging. |
| `quote_accuracy.quote_accuracy_ratio` | 1.0000 | 1.0000 |
| `quote_accuracy.quotes_found` | 2 | 1 |
| `quote_accuracy.quotes_verified_exact` | 2 | 1 |
| `redundancy.duplicate_headings` | 0 | 0 |
| `redundancy.duplicate_sentence_ratio` | 0.0000 | 0.0000 |
| `redundancy.repeated_paragraphs` | 0 | 0 |
| `structure.duplicate_headings` | 0 | 0 |
| `structure.empty_sections` | 1 | 0 |
| `structure.errors` | 1 | 0 |
| `structure.malformed_headings` | 0 | 0 |
| `structure.missing_sections` | 2 | 0 |
| `structure.truncated` | False | False |
| `structure.unclosed_code_fences` | False | False |
| `structure.valid_after_validation` | False | True |
| `structure.warnings` | 2 | 0 |

Heuristic metrics only; inspect outputs manually for semantic quality.
