from __future__ import annotations

from markdown import fix_markdown, validate_markdown


def test_duplicate_headings_detected_and_merged():
    text = """# Title

## Executive Summary

First summary content.

## Key Insights

- Insight one.

## Detailed Notes

Detailed content here.

## Detailed Notes

More unique detailed content here.

## Final Takeaways

- Final point.
"""
    validation = validate_markdown(text)
    assert "Detailed Notes" in validation.duplicate_headings

    fixed, fixed_validation = fix_markdown(text)
    assert fixed.count("## Detailed Notes") == 1
    assert "More unique detailed content here." in fixed
    assert not fixed_validation.duplicate_headings


def test_empty_sections_detected_and_removed():
    text = """# Title

## Executive Summary

Summary content.

## Important Quotes

## Detailed Notes

Real content.

## Final Takeaways

- Done.
"""
    validation = validate_markdown(text)
    assert "Important Quotes" in validation.empty_sections

    fixed, fixed_validation = fix_markdown(text)
    assert "## Important Quotes" not in fixed
    assert not fixed_validation.empty_sections


def test_repeated_paragraphs_detected_and_removed():
    paragraph = "This is a substantially long repeated paragraph that should only appear once in the final document."
    text = f"""# Title

## Executive Summary

{paragraph}

## Detailed Notes

{paragraph}

Unique content remains here.

## Final Takeaways

- Done.
"""
    validation = validate_markdown(text)
    assert validation.repeated_paragraphs

    fixed, fixed_validation = fix_markdown(text)
    assert fixed.count(paragraph) == 1
    assert "Unique content remains here." in fixed
    assert not fixed_validation.repeated_paragraphs


def test_missing_required_sections_reported():
    text = """# Title

## Executive Summary

Only summary.
"""
    validation = validate_markdown(
        text,
        required_sections=["Executive Summary", "Detailed Notes", "Final Takeaways"],
    )
    assert "Detailed Notes" in validation.missing_sections
    assert "Final Takeaways" in validation.missing_sections


def test_unclosed_code_fence_detected_and_closed():
    text = """# Title

## Executive Summary

Summary.

## Detailed Notes

```python
print("hello")

## Final Takeaways

- Done.
"""
    validation = validate_markdown(text)
    assert validation.unclosed_code_fences

    fixed, fixed_validation = fix_markdown(text)
    assert fixed.count("```") % 2 == 0
    assert not fixed_validation.unclosed_code_fences


def test_malformed_and_incomplete_headings_fixed():
    text = """# Title

##Executive Summary

Summary text.

##

## Final Takeaways

- Done.
"""
    validation = validate_markdown(text)
    assert validation.malformed_headings
    assert validation.incomplete_headings

    fixed, fixed_validation = fix_markdown(text)
    assert "## Executive Summary" in fixed
    assert not fixed_validation.malformed_headings
    assert not fixed_validation.incomplete_headings


def test_truncation_detected_from_flag_or_heuristic():
    validation = validate_markdown("## Executive Summary\n\nIncomplete sentence and", is_truncated=False)
    assert validation.truncated

    validation_flag = validate_markdown("## Executive Summary\n\nDone.", is_truncated=True)
    assert validation_flag.truncated


def test_ocr_section_removed_without_ocr_but_kept_with_ocr():
    text = """# Title

## Executive Summary

Summary text.

## Additional Visual Information

On-screen slide says hello.

## Final Takeaways

- Done.
"""
    assert validate_markdown(text, has_ocr=False).unexpected_ocr_section
    fixed_no_ocr, _ = fix_markdown(text, has_ocr=False)
    assert "Additional Visual Information" not in fixed_no_ocr

    fixed_with_ocr, _ = fix_markdown(text, has_ocr=True)
    assert "Additional Visual Information" in fixed_with_ocr
    assert "On-screen slide says hello." in fixed_with_ocr


def test_placeholder_only_sections_are_removed():
    text = """# Title

## Executive Summary

Summary content.

## Important Quotes

No quotes were found in the provided structured data.

## Final Takeaways

- Done.
"""
    validation = validate_markdown(text)
    assert "Important Quotes" in validation.empty_sections

    fixed, fixed_validation = fix_markdown(text)
    assert "## Important Quotes" not in fixed
    assert not fixed_validation.empty_sections


def test_unverified_quotes_removed_from_final_markdown():
    from grounding import sanitize_markdown_quotes

    transcript = "[0.00 --> 3.00] Focus is a skill that you can train."
    markdown = """# Title

## Executive Summary

Summary.

## Important Quotes

- "Focus is a skill that you can train."
- "This quotation was invented."

## Final Takeaways

- Done.
"""
    cleaned, report = sanitize_markdown_quotes(markdown, transcript)
    assert "Focus is a skill that you can train." in cleaned
    assert "invented" not in cleaned
    assert report["removed_count"] == 1
