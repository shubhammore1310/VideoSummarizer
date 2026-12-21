from __future__ import annotations

import json

from factcheck import FactChecker, RateLimitError, render_factcheck_markdown
from schemas import ConsolidatedKnowledge, Claim, Topic


def knowledge_with_claim(text="Sleep improves memory.", claim_type="scientific_claim"):
    return ConsolidatedKnowledge(
        topics=[
            Topic(
                name="Sleep",
                claims=[
                    Claim(
                        text=text,
                        evidence=text,
                        timestamp=5.0,
                        chunk_id=1,
                        claim_id="claim_001",
                        claim_type=claim_type,
                    )
                ],
            )
        ]
    )


def crossref_payload():
    return {
        "message": {
            "items": [
                {
                    "title": ["Sleep and memory consolidation"],
                    "DOI": "10.1000/example",
                    "URL": "https://doi.org/10.1000/example",
                    "published-print": {"date-parts": [[2024, 5, 1]]},
                    "author": [{"given": "Ada", "family": "Lovelace"}],
                    "abstract": "<jats:p>Sleep supports memory consolidation.</jats:p>",
                }
            ]
        }
    }


def test_supported_claim_preserves_source_metadata_and_claim_text(tmp_path):
    calls = []

    def http_get(url):
        calls.append(url)
        return crossref_payload()

    def verifier(claim_text, sources):
        assert claim_text == "Sleep improves memory."
        assert sources and sources[0]["doi"] == "10.1000/example"
        return json.dumps(
            {
                "status": "SUPPORTED",
                "rationale": "Retrieved paper addresses sleep and memory consolidation.",
                "supporting_source_ids": [1],
            }
        )

    checker = FactChecker(
        sources=("crossref",),
        cache_path=tmp_path / "cache.json",
        http_get=http_get,
    )
    report = checker.verify_claims(
        knowledge_with_claim(),
        llm_verifier=verifier,
    )
    item = report["claims"][0]
    assert item["status"] == "SUPPORTED"
    assert item["claim"] == "Sleep improves memory."
    assert item["timestamp"] == 5.0
    assert item["chunk_id"] == 1
    assert item["sources"][0]["title"] == "Sleep and memory consolidation"
    assert item["sources"][0]["doi"] == "10.1000/example"
    assert item["sources"][0]["published_date"] == "2024-05-01"
    assert report["summary"]["claims_supported"] == 1
    assert len(calls) == 1


def test_contradicted_and_mixed_statuses(tmp_path):
    for status in ("CONTRADICTED", "MIXED"):
        checker = FactChecker(
            sources=("crossref",),
            cache_path=tmp_path / f"{status}.json",
            http_get=lambda url: crossref_payload(),
        )
        report = checker.verify_claims(
            knowledge_with_claim(),
            llm_verifier=lambda claim, sources, s=status: {
                "status": s,
                "rationale": "Test assessment.",
                "supporting_source_ids": [1],
            },
        )
        assert report["claims"][0]["status"] == status


def test_missing_evidence_results_in_unverified_for_verifiable_claim(tmp_path):
    checker = FactChecker(
        sources=("crossref",),
        cache_path=tmp_path / "cache.json",
        http_get=lambda url: {"message": {"items": []}},
    )
    report = checker.verify_claims(knowledge_with_claim())
    item = report["claims"][0]
    assert item["status"] == "UNVERIFIED"
    assert item["sources"] == []
    assert "No external sources" in item["rationale"]


def test_non_verifiable_claim_is_not_applicable_without_api_calls(tmp_path):
    calls = []

    def http_get(url):
        calls.append(url)
        return crossref_payload()

    checker = FactChecker(
        sources=("crossref",),
        cache_path=tmp_path / "cache.json",
        http_get=http_get,
    )
    report = checker.verify_claims(
        knowledge_with_claim("I personally prefer morning study.", "anecdote")
    )
    assert report["claims"][0]["status"] == "NOT_APPLICABLE"
    assert calls == []


def test_api_failure_is_reported_without_fabricating_sources(tmp_path):
    def http_get(url):
        raise RuntimeError("service unavailable")

    checker = FactChecker(
        sources=("crossref",),
        cache_path=tmp_path / "cache.json",
        http_get=http_get,
        max_retries=0,
    )
    report = checker.verify_claims(knowledge_with_claim())
    item = report["claims"][0]
    assert item["status"] == "UNVERIFIED"
    assert item["sources"] == []
    assert item["errors"]
    assert report["summary"]["source_errors"] == 1


def test_rate_limit_is_handled_with_bounded_retry(tmp_path):
    calls = []
    sleeps = []

    def http_get(url):
        calls.append(url)
        raise RateLimitError("HTTP 429")

    checker = FactChecker(
        sources=("crossref",),
        cache_path=tmp_path / "cache.json",
        http_get=http_get,
        max_retries=1,
        retry_delay=0.01,
        sleep_fn=lambda seconds: sleeps.append(seconds),
    )
    report = checker.verify_claims(knowledge_with_claim())
    assert len(calls) == 2
    assert sleeps == [0.01]
    assert report["claims"][0]["status"] == "UNVERIFIED"
    assert report["claims"][0]["errors"]


def test_cache_reused_across_calls(tmp_path):
    calls = []

    def http_get(url):
        calls.append(url)
        return crossref_payload()

    cache_path = tmp_path / "cache.json"
    verifier = lambda claim, sources: {
        "status": "SUPPORTED",
        "rationale": "ok",
        "supporting_source_ids": [1],
    }

    checker = FactChecker(
        sources=("crossref",),
        cache_path=cache_path,
        http_get=http_get,
    )
    checker.verify_claims(knowledge_with_claim(), llm_verifier=verifier)
    assert len(calls) == 1

    second_calls = []
    checker2 = FactChecker(
        sources=("crossref",),
        cache_path=cache_path,
        http_get=lambda url: second_calls.append(url) or crossref_payload(),
    )
    report = checker2.verify_claims(knowledge_with_claim(), llm_verifier=verifier)
    assert second_calls == []
    assert report["summary"]["cache_hits"] == 1
    assert report["claims"][0]["sources"][0]["doi"] == "10.1000/example"


def test_supported_status_downgraded_without_selected_source(tmp_path):
    checker = FactChecker(
        sources=("crossref",),
        cache_path=tmp_path / "cache.json",
        http_get=lambda url: crossref_payload(),
    )
    report = checker.verify_claims(
        knowledge_with_claim(),
        llm_verifier=lambda claim, sources: {
            "status": "SUPPORTED",
            "rationale": "No source selected.",
            "supporting_source_ids": [],
        },
    )
    assert report["claims"][0]["status"] == "UNVERIFIED"
    assert report["claims"][0]["sources"]


def test_factcheck_markdown_rendering_keeps_speaker_claim_separate(tmp_path):
    checker = FactChecker(
        sources=("crossref",),
        cache_path=tmp_path / "cache.json",
        http_get=lambda url: crossref_payload(),
    )
    report = checker.verify_claims(
        knowledge_with_claim(),
        llm_verifier=lambda claim, sources: {
            "status": "SUPPORTED",
            "rationale": "Relevant evidence found.",
            "supporting_source_ids": [1],
        },
    )
    rendered = render_factcheck_markdown(report)
    assert "## External Fact-Check" in rendered
    assert "Sleep improves memory." in rendered
    assert "SUPPORTED" in rendered
    assert "[Sleep and memory consolidation](https://doi.org/10.1000/example)" in rendered
    assert "DOI: 10.1000/example" in rendered
