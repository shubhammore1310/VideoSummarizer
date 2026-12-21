from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote_plus
from urllib.request import Request, urlopen

from consolidation import normalize_whitespace, numeric_values
from schemas import Claim, ConsolidatedKnowledge


logger = logging.getLogger(__name__)

VALID_STATUSES = {
    "SUPPORTED",
    "CONTRADICTED",
    "MIXED",
    "UNVERIFIED",
    "NOT_APPLICABLE",
}
DEFAULT_SOURCES = ("pubmed", "crossref", "openalex", "semantic_scholar")
VERIFIABLE_TYPES = {"fact", "scientific_claim", "statistic"}
NON_VERIFIABLE_TYPES = {"opinion", "anecdote", "recommendation", "definition"}


class RateLimitError(RuntimeError):
    pass


def default_http_get(url: str, timeout: float = 15.0) -> dict[str, Any]:
    request = Request(
        url,
        headers={
            "User-Agent": "VideoSummarizer/1.0 (fact-checking; contact: local-user)",
            "Accept": "application/json",
        },
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            payload = response.read().decode("utf-8", errors="replace")
    except Exception as exc:
        status = getattr(exc, "code", None)
        if status == 429:
            raise RateLimitError(f"HTTP 429 rate limit from {url}") from exc
        raise RuntimeError(f"HTTP request failed for {url}: {exc}") from exc

    try:
        data = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON response from {url}") from exc

    if not isinstance(data, dict):
        raise RuntimeError(f"Unexpected JSON response shape from {url}")
    return data


def _strip_markup(text: str) -> str:
    cleaned = re.sub(r"<[^>]+>", " ", str(text or ""))
    return normalize_whitespace(cleaned)


def _first(value: Any) -> Any:
    if isinstance(value, list) and value:
        return value[0]
    return value


def _date_from_parts(parts: Any) -> str | None:
    try:
        if isinstance(parts, list) and parts:
            date_parts = parts[0]
            if isinstance(date_parts, list) and date_parts:
                return "-".join(str(int(x)).zfill(2) for x in date_parts[:3])
    except Exception:
        pass
    return None


def search_pubmed(
    query: str,
    http_get: Callable[[str], dict[str, Any]],
    max_results: int = 3,
) -> list[dict[str, Any]]:
    search_url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
        f"?db=pubmed&term={quote_plus(query)}&retmode=json&retmax={max_results}"
    )
    data = http_get(search_url)
    ids = data.get("esearchresult", {}).get("idlist", [])
    if not ids:
        return []

    summary_url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
        f"?db=pubmed&id={','.join(ids)}&retmode=json"
    )
    summary = http_get(summary_url)
    result = summary.get("result", {})
    sources: list[dict[str, Any]] = []

    for pmid in ids:
        item = result.get(pmid)
        if not isinstance(item, dict):
            continue
        doi = None
        for article_id in item.get("articleids", []) or []:
            if isinstance(article_id, dict) and article_id.get("idtype") == "doi":
                doi = article_id.get("value")
                break
        authors = [
            author.get("name", "")
            for author in item.get("authors", []) or []
            if isinstance(author, dict) and author.get("name")
        ]
        sources.append(
            {
                "provider": "pubmed",
                "title": normalize_whitespace(item.get("title", "")),
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                "doi": doi,
                "pmid": str(pmid),
                "published_date": normalize_whitespace(item.get("pubdate", "")) or None,
                "authors": authors,
                "abstract_snippet": "",
            }
        )

    return [source for source in sources if source["title"]][:max_results]


def search_crossref(
    query: str,
    http_get: Callable[[str], dict[str, Any]],
    max_results: int = 3,
) -> list[dict[str, Any]]:
    url = (
        "https://api.crossref.org/works"
        f"?query={quote_plus(query)}&rows={max_results}"
    )
    data = http_get(url)
    items = data.get("message", {}).get("items", [])
    sources: list[dict[str, Any]] = []

    for item in items or []:
        if not isinstance(item, dict):
            continue
        title = _strip_markup(_first(item.get("title", "")) or "")
        if not title:
            continue
        doi = item.get("DOI")
        published = None
        for field in ("published-print", "published-online", "published", "created"):
            date_info = item.get(field)
            if isinstance(date_info, dict):
                published = _date_from_parts(date_info.get("date-parts"))
                if published:
                    break
        authors = []
        for author in item.get("author", []) or []:
            if isinstance(author, dict):
                name = " ".join(
                    part for part in [author.get("given"), author.get("family")] if part
                ).strip()
                if name:
                    authors.append(name)
        sources.append(
            {
                "provider": "crossref",
                "title": title,
                "url": item.get("URL") or (f"https://doi.org/{doi}" if doi else None),
                "doi": doi,
                "pmid": None,
                "published_date": published,
                "authors": authors,
                "abstract_snippet": _strip_markup(item.get("abstract", ""))[:600],
            }
        )

    return sources[:max_results]


def search_openalex(
    query: str,
    http_get: Callable[[str], dict[str, Any]],
    max_results: int = 3,
) -> list[dict[str, Any]]:
    url = (
        "https://api.openalex.org/works"
        f"?search={quote_plus(query)}&per-page={max_results}"
    )
    data = http_get(url)
    results = data.get("results", [])
    sources: list[dict[str, Any]] = []

    for item in results or []:
        if not isinstance(item, dict):
            continue
        title = normalize_whitespace(item.get("title", ""))
        if not title:
            continue
        doi = item.get("doi")
        if doi:
            doi = re.sub(r"^https?://doi\.org/", "", str(doi))
        location = item.get("primary_location") or {}
        source_url = (
            location.get("landing_page_url")
            if isinstance(location, dict)
            else None
        )
        authors = []
        for authorship in item.get("authorships", []) or []:
            if isinstance(authorship, dict):
                author = authorship.get("author") or {}
                if isinstance(author, dict) and author.get("display_name"):
                    authors.append(author["display_name"])
        sources.append(
            {
                "provider": "openalex",
                "title": title,
                "url": source_url or (f"https://doi.org/{doi}" if doi else item.get("id")),
                "doi": doi,
                "pmid": None,
                "published_date": item.get("publication_date"),
                "authors": authors,
                "abstract_snippet": "",
            }
        )

    return sources[:max_results]


def search_semantic_scholar(
    query: str,
    http_get: Callable[[str], dict[str, Any]],
    max_results: int = 3,
) -> list[dict[str, Any]]:
    url = (
        "https://api.semanticscholar.org/graph/v1/paper/search"
        f"?query={quote_plus(query)}&limit={max_results}"
        "&fields=title,year,url,externalIds,abstract,authors,publicationDate"
    )
    data = http_get(url)
    results = data.get("data", [])
    sources: list[dict[str, Any]] = []

    for item in results or []:
        if not isinstance(item, dict):
            continue
        title = normalize_whitespace(item.get("title", ""))
        if not title:
            continue
        external = item.get("externalIds") or {}
        authors = [
            author.get("name", "")
            for author in item.get("authors", []) or []
            if isinstance(author, dict) and author.get("name")
        ]
        sources.append(
            {
                "provider": "semantic_scholar",
                "title": title,
                "url": item.get("url"),
                "doi": external.get("DOI") if isinstance(external, dict) else None,
                "pmid": external.get("PubMed") if isinstance(external, dict) else None,
                "published_date": item.get("publicationDate")
                or (str(item.get("year")) if item.get("year") else None),
                "authors": authors,
                "abstract_snippet": normalize_whitespace(item.get("abstract", ""))[:600],
            }
        )

    return sources[:max_results]


PROVIDER_FUNCTIONS = {
    "pubmed": search_pubmed,
    "crossref": search_crossref,
    "openalex": search_openalex,
    "semantic_scholar": search_semantic_scholar,
}


def is_verifiable_claim(claim: Claim) -> bool:
    claim_type = normalize_whitespace(claim.claim_type).lower()
    if claim_type in VERIFIABLE_TYPES:
        return True
    if claim_type in NON_VERIFIABLE_TYPES:
        return False
    return bool(numeric_values(claim.text))


class FactChecker:
    def __init__(
        self,
        *,
        sources: tuple[str, ...] = DEFAULT_SOURCES,
        cache_path: Path | None = None,
        http_get: Callable[[str], dict[str, Any]] | None = None,
        max_results: int = 3,
        timeout: float = 15.0,
        max_retries: int = 1,
        retry_delay: float = 0.5,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self.sources = tuple(s.lower() for s in sources)
        for source in self.sources:
            if source not in PROVIDER_FUNCTIONS:
                raise ValueError(
                    f"Unsupported fact-check source '{source}'. "
                    f"Supported: {', '.join(PROVIDER_FUNCTIONS)}"
                )
        self.cache_path = (
            Path(cache_path)
            if cache_path is not None
            else Path(os.getenv("FACTCHECK_CACHE_PATH", "models/factcheck_cache.json"))
        )
        self.http_get = http_get or (lambda url: default_http_get(url, timeout=timeout))
        self.max_results = max(1, int(max_results))
        self.max_retries = max(0, int(max_retries))
        self.retry_delay = max(0.0, float(retry_delay))
        self.sleep_fn = sleep_fn
        self._cache: dict[str, Any] | None = None

    def _load_cache(self) -> dict[str, Any]:
        if self._cache is not None:
            return self._cache
        if self.cache_path.exists():
            try:
                data = json.loads(self.cache_path.read_text(encoding="utf-8"))
                self._cache = data if isinstance(data, dict) else {}
            except (OSError, json.JSONDecodeError):
                self._cache = {}
        else:
            self._cache = {}
        return self._cache

    def _save_cache(self) -> None:
        if self._cache is None:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(
                json.dumps(self._cache, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError as exc:
            logger.warning("Could not write fact-check cache: %s", exc)

    def _provider_search(
        self,
        provider: str,
        query: str,
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None, bool]:
        cache = self._load_cache()
        cache_key = f"{provider}|{query.lower()}"
        if cache_key in cache:
            cached = cache[cache_key]
            return list(cached.get("sources", [])), None, True

        last_error: Exception | None = None
        attempts = self.max_retries + 1

        for attempt in range(attempts):
            try:
                results = PROVIDER_FUNCTIONS[provider](
                    query,
                    self.http_get,
                    self.max_results,
                )
                cache[cache_key] = {"sources": results}
                self._save_cache()
                return results, None, False
            except RateLimitError as exc:
                last_error = exc
                if attempt < attempts - 1:
                    self.sleep_fn(self.retry_delay)
                    continue
                break
            except Exception as exc:
                last_error = exc
                if attempt < attempts - 1:
                    self.sleep_fn(self.retry_delay)
                    continue
                break

        return [], {
            "provider": provider,
            "query": query,
            "error": str(last_error or "unknown error"),
        }, False

    def _classify_with_llm(
        self,
        claim: Claim,
        sources: list[dict[str, Any]],
        verifier: Callable[[str, list[dict[str, Any]]], Any],
    ) -> tuple[str, str, list[dict[str, Any]], str | None]:
        try:
            result = verifier(claim.text, sources)
        except Exception as exc:
            return "UNVERIFIED", f"LLM verification failed: {exc}", [], str(exc)

        if isinstance(result, str):
            try:
                result = json.loads(result)
            except json.JSONDecodeError:
                return "UNVERIFIED", "LLM verifier returned non-JSON output.", [], "invalid verifier JSON"

        if not isinstance(result, dict):
            return "UNVERIFIED", "LLM verifier returned invalid output.", [], "invalid verifier output"

        status = str(result.get("status", "UNVERIFIED")).strip().upper()
        rationale = normalize_whitespace(result.get("rationale", ""))
        if status not in VALID_STATUSES:
            status = "UNVERIFIED"
            rationale = rationale or "LLM verifier returned an unsupported status."

        selected_indices = result.get("supporting_source_ids") or result.get("source_ids") or []
        selected_sources: list[dict[str, Any]] = []
        if isinstance(selected_indices, list):
            for index in selected_indices:
                try:
                    idx = int(index)
                except (TypeError, ValueError):
                    continue
                if 1 <= idx <= len(sources):
                    source = sources[idx - 1]
                    if source not in selected_sources:
                        selected_sources.append(source)

        if status in {"SUPPORTED", "CONTRADICTED", "MIXED"} and not selected_sources:
            status = "UNVERIFIED"
            rationale = (
                rationale + " No retrieved source was selected as supporting evidence."
            ).strip()

        if status == "UNVERIFIED" and not selected_sources:
            selected_sources = list(sources)

        return status, rationale, selected_sources, None

    def verify_claims(
        self,
        knowledge: ConsolidatedKnowledge | dict[str, Any],
        *,
        llm_verifier: Callable[[str, list[dict[str, Any]]], Any] | None = None,
    ) -> dict[str, Any]:
        if isinstance(knowledge, dict):
            knowledge = ConsolidatedKnowledge.model_validate(knowledge)

        claims_report: list[dict[str, Any]] = []
        source_errors: list[dict[str, Any]] = []
        cache_hits = 0
        counts = {status: 0 for status in VALID_STATUSES}
        claim_counter = 0

        for topic in knowledge.topics:
            for claim in topic.claims:
                claim_counter += 1
                claim_id = claim.claim_id or f"claim_{claim_counter:03d}"
                base = {
                    "claim_id": claim_id,
                    "claim": claim.text,
                    "claim_type": claim.claim_type,
                    "attribution": claim.attribution,
                    "timestamp": claim.timestamp,
                    "chunk_id": claim.chunk_id,
                    "source_chunk_ids": list(claim.source_chunk_ids),
                    "evidence": claim.evidence,
                    "topic": topic.name,
                }

                if not is_verifiable_claim(claim):
                    counts["NOT_APPLICABLE"] += 1
                    claims_report.append(
                        {
                            **base,
                            "status": "NOT_APPLICABLE",
                            "rationale": "Claim is not objectively verifiable by the enabled external sources.",
                            "sources": [],
                            "errors": [],
                        }
                    )
                    continue

                query = normalize_whitespace(claim.text)[:240]
                sources: list[dict[str, Any]] = []
                claim_errors: list[dict[str, Any]] = []

                for provider in self.sources:
                    found, error, cache_hit = self._provider_search(provider, query)
                    if cache_hit:
                        cache_hits += 1
                    if error:
                        claim_errors.append(error)
                        source_errors.append(error)
                    for source in found:
                        if source not in sources:
                            sources.append(source)

                if not sources:
                    status = "UNVERIFIED"
                    rationale = "No external sources were retrieved for this claim."
                    selected_sources: list[dict[str, Any]] = []
                    if claim_errors:
                        rationale += " Provider errors: " + "; ".join(
                            f"{err['provider']}: {err['error']}"
                            for err in claim_errors
                        )
                elif llm_verifier is not None:
                    status, rationale, selected_sources, verifier_error = (
                        self._classify_with_llm(claim, sources, llm_verifier)
                    )
                    if verifier_error:
                        claim_errors.append(
                            {
                                "provider": "llm_verifier",
                                "query": query,
                                "error": verifier_error,
                            }
                        )
                        source_errors.append(claim_errors[-1])
                else:
                    status = "UNVERIFIED"
                    rationale = (
                        "External sources were retrieved, but semantic verification "
                        "is unavailable; manual review is required. Source titles alone "
                        "do not establish support or contradiction."
                    )
                    selected_sources = list(sources)

                counts[status] += 1
                claims_report.append(
                    {
                        **base,
                        "status": status,
                        "rationale": rationale,
                        "sources": selected_sources,
                        "errors": claim_errors,
                    }
                )

        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "sources_queried": list(self.sources),
            "summary": {
                "claims_total": len(claims_report),
                **{f"claims_{status.lower()}": counts[status] for status in sorted(VALID_STATUSES)},
                "cache_hits": cache_hits,
                "source_errors": len(source_errors),
            },
            "claims": claims_report,
            "source_errors": source_errors,
        }


def render_factcheck_markdown(report: dict[str, Any]) -> str:
    verifiable = [
        item
        for item in report.get("claims", [])
        if item.get("status") != "NOT_APPLICABLE"
    ]
    if not verifiable:
        return ""

    lines = [
        "## External Fact-Check",
        "",
        "External verification is separate from transcript grounding. "
        "It reports retrieved source metadata and does not rewrite the speaker's claims.",
        "",
    ]

    for item in verifiable:
        lines.append(f"### {item['claim']}")
        lines.append("")
        lines.append(f"- **Status:** {item['status']}")
        if item.get("timestamp") is not None:
            lines.append(f"- **Timestamp:** {float(item['timestamp']):.2f}s")
        if item.get("rationale"):
            lines.append(f"- **Assessment:** {item['rationale']}")
        sources = item.get("sources") or []
        if sources:
            lines.append("- **Retrieved Sources:**")
            for source in sources:
                title = source.get("title") or "Untitled source"
                url = source.get("url")
                provider = source.get("provider", "external")
                details = [provider]
                if source.get("published_date"):
                    details.append(str(source["published_date"]))
                if source.get("doi"):
                    details.append(f"DOI: {source['doi']}")
                if source.get("pmid"):
                    details.append(f"PMID: {source['pmid']}")
                link = f"[{title}]({url})" if url else title
                lines.append(f"  - {link} ({'; '.join(details)})")
        lines.append("")

    return "\n".join(lines).strip() + "\n"
