import json
import os
from typing import Any
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

os.environ["DATABASE_URL"] = "sqlite://"
os.environ["GEMINI_API_KEY"] = ""

from app.core.database.base import Base
from app.models.integration import Integration
from app.intelligence.ai.errors import AIServiceUnavailableError
from app.intelligence.ai.model_router.registry import ModelRegistry
from app.intelligence.ai.llm.groq_provider import GroqProvider
from app.intelligence.ai.llm.openai_provider import OpenAIProvider
from app.intelligence.ai.llm.gemini_provider import GeminiFallbackProvider
from app.intelligence.ai.llm.huggingface_provider import HuggingFaceProvider
from app.intelligence.ai.llm.nvidia_provider import NvidiaProvider
from app.services.integrations.integration_tool_service import IntegrationToolService, ToolCallResult
from app.services.integrations.integration_execution_engine import IntegrationExecutionEngine
from app.services.integrations.provider_registry import ProviderRegistry
from app.services.orchestrator.response_pipeline import ResponsePipeline


engine = create_engine(
    "sqlite://",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base.metadata.create_all(bind=engine)


def make_db() -> Session:
    return TestingSessionLocal()


# ---------------------------------------------------------------------------
# 1. Provider Tool Compatibility & Wire Parsing Tests
# ---------------------------------------------------------------------------

def test_groq_primary_registered_with_tool_use():
    """groq-primary model definition must report supports_tools=True and tool_use capability."""
    registry = ModelRegistry()
    groq_def = registry.get("groq-primary")
    assert groq_def is not None
    assert groq_def.supports_tools is True
    assert "tool_use" in groq_def.capabilities


def test_unsupported_providers_reject_tools():
    """Providers without tool support must reject requests with tools."""
    tools = [{"type": "function", "function": {"name": "test_tool"}}]

    openai_prov = OpenAIProvider()
    with pytest.raises(AIServiceUnavailableError) as exc_openai:
        OpenAIProvider._reject_unsupported_tools(tools)
    assert exc_openai.value.category == "unsupported_tools"

    with pytest.raises(AIServiceUnavailableError) as exc_gemini:
        GeminiFallbackProvider._reject_unsupported_tools(tools)
    assert exc_gemini.value.category == "unsupported_tools"

    with pytest.raises(AIServiceUnavailableError) as exc_hf:
        HuggingFaceProvider._reject_unsupported_tools(tools)
    assert exc_hf.value.category == "unsupported_tools"

    with pytest.raises(AIServiceUnavailableError) as exc_nv:
        NvidiaProvider._reject_unsupported_tools(tools)
    assert exc_nv.value.category == "unsupported_tools"


def test_groq_finalize_tool_calls_assembled():
    """GroqProvider._finalize_tool_calls must assemble indexed tool calls with parsed arguments."""
    accumulated = {
        0: {
            "id": "call_123",
            "type": "function",
            "name": "google_calendar_find_event",
            "arguments": '{"query": "tea',
        }
    }
    # Simulate receiving the second argument fragment
    accumulated[0]["arguments"] += 'm meeting"}'

    finalized = GroqProvider._finalize_tool_calls(accumulated)
    assert len(finalized) == 1
    assert finalized[0]["id"] == "call_123"
    assert finalized[0]["name"] == "google_calendar_find_event"
    assert finalized[0]["arguments"] == {"query": "team meeting"}


# ---------------------------------------------------------------------------
# 2. IntegrationToolService & Execution Engine Argument Safety
# ---------------------------------------------------------------------------

def test_tool_service_handles_non_dict_and_string_arguments():
    """execute_tool_call and _parse_tool_arguments must handle string and malformed arguments safely."""
    db = make_db()
    try:
        service = IntegrationToolService(db)

        # JSON string arguments are normalized by execute_tool_call before parsing.
        parsed_from_json = service._parse_tool_arguments("calendar.find_event", {"summary": "Check standup"})
        assert isinstance(parsed_from_json, dict)
        assert parsed_from_json["summary"] == "Check standup"

        # Non-dict arguments fallback to empty dict
        parsed_from_none = service._parse_tool_arguments("calendar.find_event", None)
        assert isinstance(parsed_from_none, dict)
        assert parsed_from_none.get("summary") == ""

        # Unknown tool returns clean error
        res_unknown = service.execute_tool_call("unknown_tool_xyz", {}, "user-1")
        assert res_unknown.success is False
        assert "Unknown tool" in (res_unknown.error or "")
    finally:
        db.close()


def test_execute_tool_call_requires_confirmation_for_protected_actions():
    """Consequential capabilities like email.send must require user confirmation."""
    db = make_db()
    try:
        service = IntegrationToolService(db)
        res = service.execute_tool_call(
            "gmail_send",
            {"to": "alice@example.com", "subject": "Hi", "body": "Hello"},
            user_id="user-1",
        )
        assert res.requires_confirmation is True
        assert res.success is False
        assert res.confirmation_prompt is not None
        assert "confirm" in res.confirmation_prompt.lower()
    finally:
        db.close()


def test_execute_tool_call_not_connected():
    """Unconnected integrations return clear not connected error."""
    db = make_db()
    try:
        service = IntegrationToolService(db)
        res = service.execute_tool_call(
            "google_calendar_find_event",
            {"query": "meet"},
            user_id="user-not-connected",
        )
        assert res.success is False
        assert "not connected" in (res.error or "").lower()
    finally:
        db.close()


def test_execution_engine_filters_arguments_for_zero_param_methods(monkeypatch: pytest.MonkeyPatch):
    """inspect.signature filtering must prevent TypeError when passing arguments to get_metadata."""
    called = {"count": 0}

    class StubTasksProvider:
        id = "google-tasks"
        name = "Google Tasks"

        def get_metadata(self, integration: Integration) -> dict:
            called["count"] += 1
            return {"provider": self.id, "status": "connected", "items": [{"title": "Team Sync"}]}

    stub = StubTasksProvider()
    monkeypatch.setattr(ProviderRegistry, "get", lambda _self, _pid: stub, raising=True)

    db = make_db()
    try:
        user_id = "user-test-zero-param"
        db.add(
            Integration(
                user_id=user_id,
                provider="google-tasks",
                provider_email="test@example.com",
                status="connected",
                metadata_json={},
            )
        )
        db.commit()

        service = IntegrationToolService(db)
        # Pass extra arguments to a capability that maps to get_metadata(integration)
        res = service.execute_tool_call(
            "google_tasks_read_tasks",
            {"request": "Find sync tasks", "extra_arg": 123},
            user_id=user_id,
        )
        assert res.success is True
        assert called["count"] == 1
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 3. Multi-Round Tool Calling in Non-Streaming (generate)
# ---------------------------------------------------------------------------

def test_generate_tool_call_loop(monkeypatch: pytest.MonkeyPatch):
    """generate() runs multi-round loop: model issues tool_call -> CEASER executes -> model returns final answer."""
    call_counts = {"generate_text_sync": 0}

    def fake_generate_text_sync(
        *,
        instructions: str,
        input_text: str,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        model_request: Any = None,
        attempt_timeout_seconds: float | None = None,
        overall_timeout_seconds: float | None = None,
        trace: dict[str, Any] | None = None,
        messages: list[dict[str, Any]] | None = None,
    ) -> str:
        call_counts["generate_text_sync"] += 1

        if call_counts["generate_text_sync"] == 1:
            # Round 1: Model issues a tool call
            if trace is not None:
                trace["tool_calls"] = [
                    {
                        "id": "call_mock_1",
                        "type": "function",
                        "name": "google_calendar_find_event",
                        "arguments": {"request": "what is on my schedule today?"},
                    }
                ]
            return ""  # Empty text when issuing tool calls
        else:
            # Round 2: Model sees tool response in messages and produces final answer
            assert messages is not None
            # Verify assistant and tool messages are in conversation
            assert any(m.get("role") == "tool" for m in messages)
            if trace is not None:
                trace["tool_calls"] = None
            return "You have 1 event today: Team Sync at 3pm."

    monkeypatch.setattr(
        "app.services.orchestrator.response_pipeline.generate_text_sync",
        fake_generate_text_sync,
        raising=True,
    )

    class StubCalendarProvider:
        id = "google-calendar"
        name = "Google Calendar"

        def find_events(self, integration: Integration, query: str | None = None) -> dict:
            return {"items": [{"summary": "Team Sync", "start": "15:00", "query": query}]}

    monkeypatch.setattr(ProviderRegistry, "get", lambda _self, _pid: StubCalendarProvider(), raising=True)

    db = make_db()
    try:
        user_id = "user-tool-loop-sync"
        db.add(
            Integration(
                user_id=user_id,
                provider="google-calendar",
                provider_email="user@example.com",
                status="connected",
                metadata_json={},
            )
        )
        db.commit()

        pipeline = ResponsePipeline()
        context = {
            "user_id": user_id,
            "db": db,
            "integration_tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "google_calendar_find_event",
                        "description": "Find calendar events",
                        "parameters": {"type": "object", "properties": {"request": {"type": "string"}}},
                    },
                }
            ],
        }

        result = pipeline.generate("What is my schedule?", context)
        assert "Team Sync at 3pm" in result
        assert call_counts["generate_text_sync"] == 2
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 4. Multi-Round Tool Calling in Streaming (_stream_generative)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_stream_generative_tool_call_loop(monkeypatch: pytest.MonkeyPatch):
    """_stream_generative() runs multi-round loop: stream yields tool output and final text."""
    call_counts = {"stream_text": 0}

    async def fake_stream_text(
        *,
        instructions: str,
        input_text: str,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        trace: dict[str, Any] | None = None,
        model_request: Any = None,
        messages: list[dict[str, Any]] | None = None,
    ):
        call_counts["stream_text"] += 1

        if call_counts["stream_text"] == 1:
            # Round 1: Model issues tool call, emits no text
            if trace is not None:
                trace["tool_calls"] = [
                    {
                        "id": "call_stream_1",
                        "type": "function",
                        "name": "google_calendar_find_event",
                        "arguments": {"request": "list events"},
                    }
                ]
            # Yield empty generator
            return
            yield  # unreachable
        else:
            # Round 2: Model yields tokens for the final natural language answer
            assert messages is not None
            assert any(m.get("role") == "tool" for m in messages)
            if trace is not None:
                trace["tool_calls"] = None
                trace["finish_reason"] = "stop"
            yield "You "
            yield "have "
            yield "a team standup."

    monkeypatch.setattr(
        "app.services.orchestrator.response_pipeline.stream_text",
        fake_stream_text,
        raising=True,
    )

    class StubCalendarProvider:
        id = "google-calendar"
        name = "Google Calendar"

        def find_events(self, integration: Integration, query: str | None = None) -> dict:
            return {"items": [{"summary": "team standup", "query": query}]}

    monkeypatch.setattr(ProviderRegistry, "get", lambda _self, _pid: StubCalendarProvider(), raising=True)

    db = make_db()
    try:
        user_id = "user-tool-loop-stream"
        db.add(
            Integration(
                user_id=user_id,
                provider="google-calendar",
                provider_email="user@example.com",
                status="connected",
                metadata_json={},
            )
        )
        db.commit()

        pipeline = ResponsePipeline()
        context = {
            "user_id": user_id,
            "db": db,
            "integration_tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "google_calendar_find_event",
                        "description": "Find calendar events",
                        "parameters": {"type": "object", "properties": {"request": {"type": "string"}}},
                    },
                }
            ],
        }

        trace: dict[str, Any] = {}
        streamed_chunks = []
        async for chunk in pipeline.stream("What is on my schedule?", context, trace=trace):
            streamed_chunks.append(chunk)

        full_streamed_text = "".join(streamed_chunks)
        assert full_streamed_text == "You have a team standup."
        assert call_counts["stream_text"] == 2
        assert trace.get("tool_calls_executed") is True
        assert trace.get("tool_call_rounds") == 1
    finally:
        db.close()


@pytest.mark.asyncio
async def test_stream_post_tool_empty_output_retries_without_duplicate_execution(monkeypatch: pytest.MonkeyPatch):
    call_counts = {"stream_text": 0, "provider": 0}

    async def fake_stream_text(
        *,
        instructions: str,
        input_text: str,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        trace: dict[str, Any] | None = None,
        model_request: Any = None,
        messages: list[dict[str, Any]] | None = None,
    ):
        call_counts["stream_text"] += 1
        assert trace is not None
        if call_counts["stream_text"] == 1:
            trace["tool_calls"] = [{
                "id": "call_retry_1",
                "type": "function",
                "name": "google_calendar_find_event",
                "arguments": {"request": "list events"},
            }]
            return
            yield
        if call_counts["stream_text"] == 2:
            assert max_output_tokens == 1800
            trace["failed_attempts"] = [{"category": "empty_output"}]
            trace["finish_reason"] = "length"
            raise AIServiceUnavailableError("Provider stream returned no usable text.", category="empty_output")
        assert max_output_tokens == 2400
        assert model_request.needs_tools is False
        assert model_request.tools is None
        assert messages is not None and any(item.get("role") == "tool" for item in messages)
        assert "The integration result is already present" in messages[0]["content"]
        trace["tool_calls"] = []
        trace["finish_reason"] = "stop"
        yield "You have one event today."

    class StubCalendarProvider:
        id = "google-calendar"
        name = "Google Calendar"

        def find_events(self, integration: Integration, query: str | None = None) -> dict:
            call_counts["provider"] += 1
            return {"items": [{"summary": "Team Sync", "query": query}]}

    monkeypatch.setattr("app.services.orchestrator.response_pipeline.stream_text", fake_stream_text, raising=True)
    monkeypatch.setattr(ProviderRegistry, "get", lambda _self, _pid: StubCalendarProvider(), raising=True)

    db = make_db()
    try:
        user_id = "user-tool-loop-retry"
        db.add(Integration(
            user_id=user_id,
            provider="google-calendar",
            provider_email="user@example.com",
            status="connected",
            metadata_json={},
        ))
        db.commit()
        context = {
            "user_id": user_id,
            "db": db,
            "integration_tools": [{
                "type": "function",
                "function": {
                    "name": "google_calendar_find_event",
                    "description": "Find calendar events",
                    "parameters": {"type": "object", "properties": {"request": {"type": "string"}}},
                },
            }],
        }
        trace: dict[str, Any] = {}
        result = "".join([chunk async for chunk in ResponsePipeline().stream(
            "What is on my schedule?", context, trace=trace,
        )])

        assert result == "You have one event today."
        assert call_counts == {"stream_text": 3, "provider": 1}
        assert trace["post_tool_retry_used"] is True
    finally:
        db.close()
