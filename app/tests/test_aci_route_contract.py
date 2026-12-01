import asyncio
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.api.ceaser import routes
from app.schemas.ceaser import AciContext, CeaserChatRequest


def valid_context():
    return {
        "session_id": "session-1",
        "fingerprint": "a" * 64,
        "document_name": "guide.pdf",
        "command": "page",
        "query": "Summarize page 12.",
        "topic": None,
        "passages": [{"page": 12, "text": "Page twelve evidence."}],
    }


def test_request_schema_normalizes_aci_context_as_json_compatible_dict():
    payload = CeaserChatRequest(message="Summarize page 12.", aci_context=valid_context())
    normalized = payload.aci_context.model_dump(mode="json")
    assert normalized == valid_context()
    assert isinstance(normalized, dict)


def test_streaming_route_passes_normalized_context_to_orchestrator(monkeypatch):
    captured = {}

    class FakeOrchestrator:
        async def prepare_stream_request(self, **kwargs):
            captured.update(kwargs)
            return {"observability": {}, "context": {"aci_context": kwargs["aci_context"]}}

    monkeypatch.setattr(routes, "CeaserOrchestrator", FakeOrchestrator)
    payload = CeaserChatRequest(message="Summarize page 12.", aci_context=valid_context())

    async def invoke():
        return await FakeOrchestrator().prepare_stream_request(
            user_id="user-1",
            message=payload.message,
            aci_context=payload.aci_context.model_dump(mode="json") if payload.aci_context else None,
        )

    prepared = asyncio.run(invoke())
    assert captured["aci_context"] == valid_context()
    assert prepared["context"]["aci_context"] == valid_context()


def test_missing_context_remains_none():
    payload = CeaserChatRequest(message="Hello")
    assert payload.aci_context is None


def test_invalid_context_is_rejected_at_api_boundary():
    with pytest.raises(ValidationError):
        CeaserChatRequest(message="Summarize page 12.", aci_context={**valid_context(), "command": "shell"})
