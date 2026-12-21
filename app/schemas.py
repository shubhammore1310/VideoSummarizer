from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Claim(BaseModel):
    model_config = ConfigDict(extra="ignore")

    text: str
    evidence: str = ""
    timestamp: float | None = None
    attribution: str = "speaker"
    claim_type: str = "statement"
    chunk_id: int | None = None
    source_chunk_ids: list[int] = Field(default_factory=list)
    additional_evidence: list[str] = Field(default_factory=list)
    source_timestamps: list[float] = Field(default_factory=list)
    claim_id: str | None = None
    numerical_values: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    confidence: str = "unverified"
    dedup_method: str = "unique"


class Recommendation(BaseModel):
    model_config = ConfigDict(extra="ignore")

    text: str
    recommendation_type: str = "general"
    context: str = ""
    evidence: str = ""
    timestamp: float | None = None
    source_claim_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _coerce_recommendation(cls, data):
        if isinstance(data, str):
            text = data.strip()
            return {"text": text, "recommendation_type": "general"}
        if isinstance(data, dict):
            data = dict(data)
            if "text" not in data:
                data["text"] = (
                    data.get("recommendation")
                    or data.get("action")
                    or data.get("description")
                    or data.get("content")
                    or ""
                )
            if "recommendation_type" not in data:
                data["recommendation_type"] = (
                    data.get("type") or data.get("category") or "general"
                )
            source_ids = data.get("source_claim_ids")
            if isinstance(source_ids, str):
                data["source_claim_ids"] = [source_ids]
            elif source_ids is None:
                data["source_claim_ids"] = []
            return data
        return data

    @model_validator(mode="after")
    def _normalize_recommendation(self):
        self.text = " ".join(str(self.text).split()).strip()
        rec_type = " ".join(str(self.recommendation_type or "general").split()).strip().lower()
        self.recommendation_type = rec_type or "general"
        self.context = " ".join(str(self.context or "").split()).strip()
        self.evidence = " ".join(str(self.evidence or "").split()).strip()
        return self


class Topic(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    explanation: str = ""
    claims: list[Claim] = Field(default_factory=list)
    examples: list[str] = Field(default_factory=list)
    methods: list[str] = Field(default_factory=list)
    recommendations: list[Recommendation] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _coerce_topic_lists(cls, data):
        if not isinstance(data, dict):
            return data
        data = dict(data)
        aliases = {"method": "methods", "limitation": "limitations", "example": "examples"}
        for alias, target in aliases.items():
            if target not in data and alias in data:
                data[target] = data[alias]
        for field_name in ("examples", "methods", "limitations"):
            value = data.get(field_name)
            if value is None:
                data[field_name] = []
                continue
            items = value if isinstance(value, list) else [value]
            normalized = []
            for item in items:
                if isinstance(item, str):
                    text = item.strip()
                elif isinstance(item, dict):
                    text = (
                        item.get("text")
                        or item.get("method")
                        or item.get("example")
                        or item.get("limitation")
                        or item.get("description")
                        or item.get("procedure")
                        or ""
                    )
                    text = " ".join(str(text).split()).strip()
                else:
                    text = " ".join(str(item).split()).strip()
                if text:
                    normalized.append(text)
            data[field_name] = normalized
        return data


class Quote(BaseModel):
    model_config = ConfigDict(extra="ignore")

    text: str
    timestamp: float | None = None
    speaker: str | None = None
    chunk_id: int | None = None
    source_chunk_ids: list[int] = Field(default_factory=list)


class Resource(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    type: str = "resource"
    context: str = ""
    chunk_id: int | None = None
    source_chunk_ids: list[int] = Field(default_factory=list)


class ChunkExtraction(BaseModel):
    model_config = ConfigDict(extra="ignore")

    chunk_id: int
    start_time: float = 0.0
    end_time: float = 0.0
    topics: list[Topic]
    quotes: list[Quote] = Field(default_factory=list)
    people: list[str] = Field(default_factory=list)
    resources: list[Resource] = Field(default_factory=list)
    urls: list[str] = Field(default_factory=list)


class ConsolidatedKnowledge(BaseModel):
    model_config = ConfigDict(extra="ignore")

    topics: list[Topic] = Field(default_factory=list)
    quotes: list[Quote] = Field(default_factory=list)
    people: list[str] = Field(default_factory=list)
    resources: list[Resource] = Field(default_factory=list)
    urls: list[str] = Field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()


class KeyInsight(BaseModel):
    model_config = ConfigDict(extra="ignore")

    title: str
    explanation: str
    source_claim_ids: list[str] = Field(default_factory=list)


class DetailedNote(BaseModel):
    model_config = ConfigDict(extra="ignore")

    topic: str
    content: str
    source_claim_ids: list[str] = Field(default_factory=list)


class ScientificClaimOut(BaseModel):
    model_config = ConfigDict(extra="ignore")

    claim: str
    explanation: str = ""
    attribution: str = "speaker"
    qualification: str = ""
    study_details: str = ""
    limitations: list[str] = Field(default_factory=list)
    timestamp: float | None = None
    evidence: str = ""
    source_claim_ids: list[str] = Field(default_factory=list)


class DocumentQuote(BaseModel):
    model_config = ConfigDict(extra="ignore")

    text: str
    speaker: str | None = None
    timestamp: float | None = None
    source_claim_ids: list[str] = Field(default_factory=list)


class PersonResource(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    type: str = "resource"
    context: str = ""


class FinalDocument(BaseModel):
    model_config = ConfigDict(extra="ignore")

    title: str
    executive_summary: str
    key_insights: list[KeyInsight] = Field(default_factory=list)
    detailed_notes: list[DetailedNote] = Field(default_factory=list)
    scientific_claims: list[ScientificClaimOut] = Field(default_factory=list)
    actionable_takeaways: list[str] = Field(default_factory=list)
    important_quotes: list[DocumentQuote] = Field(default_factory=list)
    people_and_resources: list[PersonResource] = Field(default_factory=list)
    additional_visual_information: list[str] = Field(default_factory=list)
    final_takeaways: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _coerce_common_llm_shapes(cls, data):
        if not isinstance(data, dict):
            return data

        data = dict(data)

        aliases = {
            "executive_summary": ("summary", "overview"),
            "key_insights": ("insights", "key_points"),
            "detailed_notes": ("notes", "detailed_notes"),
            "scientific_claims": ("scientific_claims_and_statistics", "statistics"),
            "actionable_takeaways": ("takeaways", "action_items"),
            "important_quotes": ("quotes",),
            "people_and_resources": ("resources", "people_mentioned"),
            "final_takeaways": ("conclusion", "key_takeaways"),
        }
        for target, candidates in aliases.items():
            if target not in data:
                for candidate in candidates:
                    if candidate in data:
                        data[target] = data[candidate]
                        break

        if isinstance(data.get("executive_summary"), list):
            data["executive_summary"] = " ".join(
                str(item).strip() for item in data["executive_summary"] if str(item).strip()
            )
        if isinstance(data.get("title"), (int, float)):
            data["title"] = str(data["title"])

        def source_ids(value):
            if value is None:
                return []
            if isinstance(value, str):
                return [value]
            if isinstance(value, list):
                return [str(item) for item in value]
            return [str(value)]

        for field_name in (
            "actionable_takeaways",
            "final_takeaways",
            "additional_visual_information",
        ):
            value = data.get(field_name)
            if isinstance(value, str):
                data[field_name] = [value] if value.strip() else []
            elif isinstance(value, dict):
                value = [value]
            if isinstance(value, list):
                normalized_strings = []
                for item in value:
                    if isinstance(item, dict):
                        text = (
                            item.get("text")
                            or item.get("recommendation")
                            or item.get("action")
                            or item.get("description")
                            or ""
                        )
                        text = " ".join(str(text).split()).strip()
                        rec_type = " ".join(
                            str(
                                item.get("recommendation_type")
                                or item.get("type")
                                or ""
                            ).split()
                        ).strip()
                        if text and rec_type and rec_type.lower() not in {"general", "other"} and field_name == "actionable_takeaways":
                            text = f"{text} (Type: {rec_type})"
                        if text:
                            normalized_strings.append(text)
                    elif str(item).strip():
                        normalized_strings.append(str(item).strip())
                data[field_name] = normalized_strings
            elif value is None:
                data[field_name] = []

        object_fields = (
            "key_insights",
            "detailed_notes",
            "scientific_claims",
            "important_quotes",
            "people_and_resources",
        )
        for field_name in object_fields:
            value = data.get(field_name)
            if value is None:
                data[field_name] = []
                continue
            entries = value if isinstance(value, list) else [value]
            normalized = []

            for entry in entries:
                if isinstance(entry, BaseModel):
                    normalized.append(entry)
                    continue
                if isinstance(entry, str):
                    if field_name == "key_insights":
                        entry = {"title": "Key insight", "explanation": entry}
                    elif field_name == "detailed_notes":
                        entry = {"topic": "Notes", "content": entry}
                    elif field_name == "scientific_claims":
                        entry = {"claim": entry}
                    elif field_name == "important_quotes":
                        entry = {"text": entry}
                    else:
                        entry = {"name": entry}
                elif isinstance(entry, dict):
                    entry = dict(entry)
                else:
                    continue

                if "source_claim_ids" in entry:
                    entry["source_claim_ids"] = source_ids(entry["source_claim_ids"])
                elif isinstance(entry.get("sources"), list):
                    entry["source_claim_ids"] = source_ids(entry["sources"])

                if field_name == "key_insights":
                    entry.setdefault(
                        "title",
                        entry.get("name") or entry.get("heading") or "Key insight",
                    )
                    entry.setdefault(
                        "explanation",
                        entry.get("content")
                        or entry.get("insight")
                        or entry.get("description")
                        or "",
                    )
                elif field_name == "detailed_notes":
                    entry.setdefault(
                        "topic",
                        entry.get("title") or entry.get("name") or "Notes",
                    )
                    entry.setdefault(
                        "content",
                        entry.get("notes")
                        or entry.get("explanation")
                        or entry.get("detail")
                        or "",
                    )
                elif field_name == "scientific_claims":
                    entry.setdefault(
                        "claim",
                        entry.get("text") or entry.get("statement") or "",
                    )
                    if entry.get("timestamp") == "":
                        entry["timestamp"] = None
                    if isinstance(entry.get("limitations"), str):
                        entry["limitations"] = (
                            [entry["limitations"]]
                            if entry["limitations"].strip()
                            else []
                        )
                    entry.setdefault("attribution", "speaker")
                    entry.setdefault("qualification", "")
                    entry.setdefault("study_details", "")
                elif field_name == "important_quotes":
                    entry.setdefault("text", entry.get("quote") or "")
                    if entry.get("timestamp") == "":
                        entry["timestamp"] = None
                elif field_name == "people_and_resources":
                    entry.setdefault(
                        "name",
                        entry.get("title") or entry.get("resource") or "",
                    )
                    entry.setdefault("type", entry.get("kind") or "resource")
                    entry.setdefault("context", entry.get("description") or "")

                normalized.append(entry)

            data[field_name] = normalized

        return data
