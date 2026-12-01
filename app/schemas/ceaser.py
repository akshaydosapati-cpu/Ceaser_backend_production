from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from app.schemas.rich_response import CeaserRichResponse


_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_ACI_COMMANDS = Literal["page", "topic", "document", "retrieval"]
_MAX_ACI_CONTEXT_BYTES = 11500


def _reject_control_chars(value: str, field_name: str) -> str:
    if _CONTROL_CHARS.search(value):
        raise ValueError(f"{field_name} contains unsupported control characters")
    return value


class AciPassage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    page: int = Field(ge=1, le=100000)
    text: str = Field(min_length=1, max_length=2400)

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        return _reject_control_chars(value, "passage text")


class AciTopic(BaseModel):
    model_config = ConfigDict(extra="forbid")

    number: int = Field(ge=1, le=10000)
    title: str = Field(min_length=1, max_length=200)
    page: int = Field(ge=1, le=100000)

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str) -> str:
        return _reject_control_chars(value, "topic title")


class AciContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(min_length=1, max_length=128)
    fingerprint: str = Field(min_length=64, max_length=64)
    document_name: str = Field(min_length=1, max_length=200)
    command: _ACI_COMMANDS
    query: str = Field(min_length=1, max_length=500)
    topic: AciTopic | None = None
    passages: list[AciPassage] = Field(min_length=1, max_length=5)

    @field_validator("session_id", "query")
    @classmethod
    def validate_text_fields(cls, value: str, info) -> str:
        return _reject_control_chars(value, info.field_name)

    @field_validator("fingerprint")
    @classmethod
    def validate_fingerprint(cls, value: str) -> str:
        if not _SHA256.fullmatch(value):
            raise ValueError("fingerprint must be a SHA-256 hexadecimal digest")
        return value

    @field_validator("document_name")
    @classmethod
    def validate_document_name(cls, value: str) -> str:
        value = _reject_control_chars(value, "document name")
        if any(separator in value for separator in ("/", "\\")) or value in {".", ".."}:
            raise ValueError("document name must be a basename")
        lowered = value.lower()
        if any(token in lowered for token in ("api_key", "token", "password", "secret", "bearer")):
            raise ValueError("document name contains sensitive metadata")
        return value

    @model_validator(mode="after")
    def validate_size(self):
        if len(json.dumps(self.model_dump(mode="json"), ensure_ascii=False).encode("utf-8")) > _MAX_ACI_CONTEXT_BYTES:
            raise ValueError("ACI context is too large")
        return self


class CeaserChatRequest(BaseModel):
    user_id: str | None = None
    message: str = Field(min_length=1)
    conversation_id: str | None = None
    request_id: str | None = None
    parent_message_id: str | None = None
    file_ids: list[str] = Field(default_factory=list)
    source: str | None = None
    voice: bool = False
    original_message: str | None = None
    device_id: str | None = Field(default=None, max_length=120)
    desktop_file_context: dict | None = None
    model_preference: str | None = None
    force_live_web_search: bool = False
    response_mode: str = "chat"
    aci_context: AciContext | None = None
    image_model_preference: str | None = None


class RankedMemory(BaseModel):
    id: str
    user_id: str
    memory_type: str
    content: str
    metadata: dict = Field(default_factory=dict)
    created_at: str
    score: float


class AgentContributionResponse(BaseModel):
    agent: str
    domain: str
    analysis: str
    recommendations: list[str]
    frameworks_used: list[str]
    confidence: float


class ResearchSourceResponse(BaseModel):
    title: str
    url: str
    source: str
    snippet: str
    excerpt: str | None = None
    publisher: str | None = None
    retrieved_at: str | None = None
    image_url: str | None = None
    score: float = 0


class CitationResponse(BaseModel):
    title: str
    url: str


class ResearchImageResponse(BaseModel):
    title: str
    url: str
    image_url: str
    source: str


class ResearchResultResponse(BaseModel):
    query: str
    summary: str
    key_findings: list[str]
    sources: list[ResearchSourceResponse]
    citations: list[CitationResponse]
    images: list[ResearchImageResponse] = Field(default_factory=list)
    claims: list[dict] = Field(default_factory=list)
    statistics: list[dict] = Field(default_factory=list)
    comparisons: list[dict] = Field(default_factory=list)
    confidence: float | None = None
    unresolved_questions: list[str] = Field(default_factory=list)


class WorkflowResponse(BaseModel):
    id: str
    type: str
    status: str
    steps: list[dict]
    summary: str


class SuggestionResponse(BaseModel):
    text: str
    action_type: str
    category: str
    confidence: float
    label: str | None = None
    prompt: str | None = None
    conversation_id: str | None = None
    parent_message_id: str | None = None
    topic: str | None = None


class CeaserChatResponse(BaseModel):
    scope: str
    conversation_id: str | None = None
    selected_agents: list[str]
    contributions: list[AgentContributionResponse]
    contribution_summary: str
    memories_used: list[RankedMemory]
    research: ResearchResultResponse | None = None
    workflow: WorkflowResponse | None = None
    context_summary: dict
    suggestions: list[SuggestionResponse] = Field(default_factory=list)
    response: str
    rich_response: CeaserRichResponse | None = None
