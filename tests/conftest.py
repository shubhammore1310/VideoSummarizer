from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "app"

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from chunking import TranscriptChunk  # noqa: E402
from extraction import EXTRACTION_SYSTEM_PROMPT  # noqa: E402
from summarizer import (  # noqa: E402
    BaseSummarizer,
    LLMResponse,
    SHRINK_PROMPT,
)


@pytest.fixture(autouse=True)
def _run_from_repo_root(monkeypatch):
    monkeypatch.chdir(ROOT)


SAMPLE_TRANSCRIPT = """[0.00 --> 4.00] Multitasking is a myth.
[4.00 --> 9.00] Every time you switch attention you lose up to 60% of productivity.
[9.00 --> 14.00] Plan decisions in advance and separate planning from execution.
"""


VALID_FINAL_MARKDOWN = """# Test Video

## Executive Summary

This video explains why task switching reduces productivity and how planning ahead helps.

## Key Insights

- Switching attention has a measurable cost.
- Planning decisions in advance reduces decision fatigue.

## Detailed Notes

### Task switching

The speaker explains that switching attention loses up to 60% of productivity.

## Actionable Takeaways

- Separate planning time from execution time.

## Final Takeaways

- Reduce unnecessary task switching and plan decisions earlier.
"""


class FakeSummarizer(BaseSummarizer):
    def __init__(
        self,
        *,
        final_markdown: str = VALID_FINAL_MARKDOWN,
        responses: list[str] | None = None,
        **kwargs,
    ):
        defaults = {
            "chunk_max_tokens": 80,
            "chunk_overlap_tokens": 10,
            "extraction_max_tokens": 512,
            "final_max_tokens": 512,
            "consolidation_max_tokens": 512,
            "model_context_tokens": 8192,
        }
        defaults.update(kwargs)
        super().__init__(model="fake-model", **defaults)
        self.final_markdown = final_markdown
        self.responses = list(responses or [])
        self.calls: list[dict[str, object]] = []

    @staticmethod
    def _extraction_payload(user: str) -> dict:
        chunk_id_match = re.search(r"Chunk ID:\s*(\d+)", user)
        chunk_id = int(chunk_id_match.group(1)) if chunk_id_match else 1
        start_match = re.search(r"Start timestamp:\s*([\d.]+)", user)
        end_match = re.search(r"End timestamp:\s*([\d.]+)", user)
        start = float(start_match.group(1)) if start_match else 0.0
        end = float(end_match.group(1)) if end_match else start

        chunk_text = user.split("Transcript chunk:\n", 1)[-1]
        chunk_text = chunk_text.split("\n\nReturn", 1)[0]
        first_line = next(
            (line.strip() for line in chunk_text.splitlines() if line.strip()),
            "No content",
        )
        match = re.match(
            r"\[([\d.]+)\s*-->\s*([\d.]+)\]\s*(.*)", first_line
        )
        if match:
            start = float(match.group(1))
            end = float(match.group(2))
            evidence = match.group(3).strip()
        else:
            evidence = first_line

        return {
            "chunk_id": chunk_id,
            "start_time": start,
            "end_time": end,
            "topics": [
                {
                    "name": "Task switching",
                    "explanation": "The speaker explains the cost of switching attention.",
                    "claims": [
                        {
                            "text": evidence,
                            "evidence": evidence,
                            "timestamp": start,
                            "attribution": "speaker",
                            "claim_type": "fact",
                        }
                    ],
                    "examples": [],
                    "recommendations": [],
                }
            ],
            "quotes": [],
            "people": [],
            "resources": [],
            "urls": [],
        }

    def _chat_with_meta(self, system, user, max_tokens=None):
        self.calls.append(
            {
                "system": system,
                "user": user,
                "max_tokens": max_tokens,
            }
        )

        if system == EXTRACTION_SYSTEM_PROMPT:
            if self.responses:
                content = self.responses.pop(0)
            else:
                content = json.dumps(self._extraction_payload(user))
            return LLMResponse(
                content=content,
                input_tokens=self._count_tokens(user),
                output_tokens=self._count_tokens(content),
                duration_s=0.01,
            )

        if system == SHRINK_PROMPT:
            data = json.loads(user)
            content = json.dumps(data)
            return LLMResponse(
                content=content,
                input_tokens=self._count_tokens(user),
                output_tokens=self._count_tokens(content),
                duration_s=0.01,
            )

        return LLMResponse(
            content=self.final_markdown,
            input_tokens=self._count_tokens(system + user),
            output_tokens=self._count_tokens(self.final_markdown),
            duration_s=0.01,
        )


def make_chunk(text: str, chunk_id: int = 1, start: float = 0.0, end: float = 10.0):
    return TranscriptChunk(
        chunk_id=chunk_id,
        start_time=start,
        end_time=end,
        text=text,
    )
