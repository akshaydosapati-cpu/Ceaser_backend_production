"""Offline contracts at the production wrapper/real-adapter boundary.

Do not replace provider methods with permissive **kwargs fakes: that hides both
signature drift and the ToolDefinition-to-wire serialization regression.
"""
from __future__ import annotations

import asyncio
import importlib
import json
import sys
from types import SimpleNamespace

import httpx
import pytest
from pydantic_settings.sources import DotEnvSettingsSource, EnvSettingsSource


PROVIDERS = ("openai", "gemini", "huggingface", "nvidia", "groq")
ANSWER = "A complete offline answer with enough ordinary text to avoid Gemini's short-answer retry heuristic."
TOOL_WIRE = {
    "type": "function",
    "function": {
        "name": "lookup_note",
        "description": "Look up a test note.",
        "parameters": {"type": "object", "properties": {"title": {"type": "string"}}},
    },
}


@pytest.fixture(autouse=True)
def offline_only(monkeypatch):
    # Fail outside Exception so the wrapper cannot disguise accidental HTTP as
    # a recoverable provider failure. MockTransport never uses these methods.
    def block_http(*args, **kwargs):
        pytest.fail("Real HTTP is forbidden in provider contract tests")

    async def block_async_http(*args, **kwargs):
        block_http()

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", block_http)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", block_async_http)
    # Apply before lazy application imports as well as dummy Settings creation.
    # Neither dotenv nor inherited credentials/configuration enter this suite.
    monkeypatch.setattr(EnvSettingsSource, "_load_env_vars", lambda self: {"database_url": "sqlite://"})
    monkeypatch.setattr(DotEnvSettingsSource, "_read_env_files", lambda self: {})


@pytest.fixture
def runtime(monkeypatch, offline_only):
    config = importlib.import_module("app.core.config.settings")
    dummy = config.Settings(
        _env_file=None,
        DATABASE_URL="sqlite://",
        OPENAI_API_KEY="dummy-openai",
        GEMINI_API_KEY="dummy-gemini",
        HUGGINGFACE_API_KEY="dummy-huggingface",
        NVIDIA_API_KEY="dummy-nvidia",
        GROQ_API_KEY="dummy-groq",
        HUGGINGFACE_BASE_URL="https://huggingface.invalid/v1/chat/completions",
        NVIDIA_BASE_URL="https://nvidia.invalid/v1",
        LLM_MAX_FALLBACKS=1,
    )
    monkeypatch.setattr(config, "settings", dummy)
    sync = importlib.import_module("app.intelligence.ai.sync")
    service = importlib.import_module("app.intelligence.ai.ai_provider_service").ai_provider_service
    models = importlib.import_module("app.intelligence.ai.model_router.models")
    registry = importlib.import_module("app.intelligence.ai.model_router.registry")
    routing = importlib.import_module("app.intelligence.ai.model_router.router")
    base = importlib.import_module("app.intelligence.ai.llm.base")
    errors = importlib.import_module("app.intelligence.ai.errors")
    # Also isolate modules previously imported by other tests in the same run.
    for name, module in tuple(sys.modules.items()):
        if name.startswith("app.intelligence.ai.") and hasattr(module, "settings"):
            monkeypatch.setattr(module, "settings", dummy)
    openai = importlib.import_module("app.intelligence.ai.llm.openai_provider")
    monkeypatch.setattr(openai, "_quota_blocked_until", 0.0)

    calls = []
    clients = {}
    responses = {}
    queued_responses = []

    def respond(request):
        # httpx has already JSON-serialized the REAL adapter's payload here.
        payload = json.loads(request.content)
        model = payload.get("model") or request.url.path.split("/models/")[1].split(":")[0]
        calls.append((model, payload))
        if queued_responses:
            return queued_responses.pop(0)(request, payload)
        status = responses.get(model, 200)
        if status != 200:
            return httpx.Response(status, json={"error": {"message": "offline fixture failure"}})
        streaming = payload.get("stream", False) or ":streamGenerateContent" in request.url.path
        if "generativelanguage" in request.url.host:
            data = {"candidates": [{"content": {"parts": [{"text": ANSWER}]}, "finishReason": "STOP"}]}
        elif streaming:
            data = {"choices": [{"delta": {"content": ANSWER}, "finish_reason": "stop"}]}
        else:
            data = {"choices": [{"message": {"content": ANSWER}}]}
        if streaming:
            return httpx.Response(200, text=f"data: {json.dumps(data)}\n\ndata: [DONE]\n\n", headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=data)

    def http_client(provider):
        key = (provider, asyncio.get_running_loop())
        if key not in clients:
            clients[key] = httpx.AsyncClient(transport=httpx.MockTransport(respond), trust_env=False)
        return clients[key]

    monkeypatch.setattr(base.LLMProvider, "http_client", property(http_client))

    def configure(provider_names, *, tools=False):
        definitions = [
            models.ModelDefinition(
                model_id=f"contract-{index}", provider_id=name,
                provider_model_name=f"offline-model-{index}", display_name=f"Offline {name}",
                capabilities=frozenset({"general"}), context_window=4096,
                # Deliberately exercise Groq's implemented tool payload support;
                # the configured registry currently does NOT advertise it.
                supports_tools=tools and name == "groq", priority=1000 - index * 100,
            )
            for index, name in enumerate(provider_names)
        ]
        router = routing.ModelRouter(registry=registry.ModelRegistry(definitions))
        monkeypatch.setattr(service.llm, "router", router)
        return router

    def request(mode, *, tools=None):
        return models.ModelRequest(
            request_id="offline-contract", needs_streaming=mode == "stream",
            needs_tools=bool(tools), tools=tools,
        )

    def invoke(mode, model_request, trace):
        kwargs = dict(instructions="Answer directly.", input_text="Explain this test.",
                      model_request=model_request, max_output_tokens=128, trace=trace)
        if mode == "sync":
            return sync.generate_text_sync(**kwargs)

        async def collect():
            return "".join([chunk async for chunk in sync.stream_text(**kwargs)])

        return asyncio.run(collect())

    yield SimpleNamespace(
        configure=configure, request=request, invoke=invoke, calls=calls,
        responses=responses, queued_responses=queued_responses,
        models=models, error=errors.AIServiceUnavailableError,
    )

    async def close_clients():
        for client in clients.values():
            await client.aclose()

    # Mock transports have no loop-bound sockets, including clients created on
    # the production persistent sync runner. Do not close that shared runner.
    asyncio.run(close_clients())


@pytest.mark.parametrize("mode", ("sync", "stream"))
@pytest.mark.parametrize("provider", PROVIDERS)
def test_tools_none_reaches_selected_real_adapter_before_fallback(runtime, caplog, provider, mode):
    candidates = [provider] if provider == "groq" else [provider, "groq"]
    router = runtime.configure(candidates)
    trace = {}
    text = runtime.invoke(mode, runtime.request(mode, tools=None), trace)

    # A successful Groq fallback alone is NOT evidence the primary works.
    assert router.last_selected == candidates
    assert [model for model, _ in runtime.calls] == ["offline-model-0"], (
        f"Primary {provider}.{mode} did not reach its transport; "
        f"trace={trace}; provider logs={caplog.text}"
    )
    assert text == ANSWER
    assert trace["final_provider"] == provider
    assert trace["final_status"] == "success"
    assert trace["fallback_used"] is False
    assert trace["provider_attempt"] == 1
    assert not trace.get("failed_attempts")
    assert "tools" not in runtime.calls[0][1]


@pytest.mark.parametrize("mode", ("sync", "stream"))
def test_groq_typed_request_tools_are_serialized_at_wrapper_boundary(runtime, caplog, mode):
    runtime.configure(["groq"], tools=True)
    tool = runtime.models.ToolDefinition(**TOOL_WIRE["function"])
    request = runtime.request(mode, tools=[tool])
    assert isinstance(request.tools[0], runtime.models.ToolDefinition)
    trace = {}
    try:
        text = runtime.invoke(mode, request, trace)
    except runtime.error:
        pytest.fail(
            f"Typed tools never reached Groq's transport: calls={runtime.calls}; "
            f"trace={trace}; provider logs={caplog.text}"
        )
    assert text == ANSWER
    assert len(runtime.calls) == 1
    assert runtime.calls[0][1]["tools"] == [TOOL_WIRE]
    assert trace["fallback_used"] is False


@pytest.mark.parametrize("mode", ("sync", "stream"))
def test_groq_adapter_accepts_actual_openai_wire_tool_dicts(runtime, mode):
    # Adapter control, not a ModelRequest: typed request.tools cannot contain
    # these wire envelopes. Keep real httpx serialization in this control too.
    router = runtime.configure(["groq"], tools=True)
    provider = router._provider("groq")

    async def call_adapter():
        kwargs = dict(instructions="Answer directly.", input_text="Explain this test.",
                      model="offline-model-0", tools=[TOOL_WIRE])
        if mode == "sync":
            return await provider.generate(**kwargs)
        return "".join([chunk async for chunk in provider.stream(**kwargs)])

    assert asyncio.run(call_adapter()) == ANSWER
    assert len(runtime.calls) == 1
    assert runtime.calls[0][1]["tools"] == [TOOL_WIRE]
    assert "reasoning_effort" not in runtime.calls[0][1]


@pytest.mark.parametrize("mode", ("sync", "stream"))
def test_groq_gpt_oss_tool_requests_use_low_reasoning_effort(runtime, mode):
    router = runtime.configure(["groq"], tools=True)
    provider = router._provider("groq")

    async def call_adapter():
        kwargs = dict(instructions="Answer directly.", input_text="Check the calendar.",
                      model="openai/gpt-oss-20b", tools=[TOOL_WIRE])
        if mode == "sync":
            return await provider.generate(**kwargs)
        return "".join([chunk async for chunk in provider.stream(**kwargs)])

    assert asyncio.run(call_adapter()) == ANSWER
    assert runtime.calls[0][1]["reasoning_effort"] == "low"


@pytest.mark.parametrize("mode", ("sync", "stream"))
def test_groq_gpt_oss_post_tool_requests_keep_low_reasoning_without_tools(runtime, mode):
    router = runtime.configure(["groq"], tools=True)
    provider = router._provider("groq")
    messages = [
        {"role": "system", "content": "Answer directly."},
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": "call_1", "type": "function",
            "function": {"name": "lookup_note", "arguments": '{"title":"calendar"}'},
        }]},
        {"role": "tool", "tool_call_id": "call_1", "name": "lookup_note", "content": "Team Sync at 3pm"},
    ]

    async def call_adapter():
        kwargs = dict(instructions="Answer directly.", input_text="Check the calendar.",
                      model="openai/gpt-oss-20b", tools=None, messages=messages)
        if mode == "sync":
            return await provider.generate(**kwargs)
        return "".join([chunk async for chunk in provider.stream(**kwargs)])

    assert asyncio.run(call_adapter()) == ANSWER
    assert runtime.calls[0][1]["reasoning_effort"] == "low"
    assert "tools" not in runtime.calls[0][1]


def test_groq_stream_replays_fragmented_tool_call_and_returns_post_tool_answer(runtime):
    router = runtime.configure(["groq"], tools=True)
    provider = router._provider("groq")
    first_trace = {}
    second_trace = {}

    def tool_call_response(_request, payload):
        assert payload["reasoning_effort"] == "low"
        assert payload["tools"] == [TOOL_WIRE]
        frames = [
            {"choices": [{"delta": {"tool_calls": [{
                "index": 0, "id": "call_1", "type": "function",
                "function": {"name": "lookup_note", "arguments": '{"title":"cal'},
            }]}}]},
            {"choices": [{"delta": {"tool_calls": [{
                "index": 0, "function": {"arguments": 'endar"}'},
            }]}, "finish_reason": "tool_calls"}]},
        ]
        body = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames)
        return httpx.Response(200, text=f"{body}data: [DONE]\n\n", headers={"content-type": "text/event-stream"})

    def final_answer_response(_request, payload):
        assert "tools" not in payload
        assert payload["reasoning_effort"] == "low"
        assert [message["role"] for message in payload["messages"]] == [
            "system", "user", "assistant", "tool",
        ]
        assert payload["messages"][2]["tool_calls"][0]["id"] == "call_1"
        assert payload["messages"][3] == {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "lookup_note",
            "content": "Team Sync at 3pm",
        }
        frame = {"choices": [{"delta": {"content": "Team Sync is at 3pm."}, "finish_reason": "stop"}]}
        return httpx.Response(
            200,
            text=f"data: {json.dumps(frame)}\n\ndata: [DONE]\n\n",
            headers={"content-type": "text/event-stream"},
        )

    runtime.queued_responses.extend([tool_call_response, final_answer_response])

    async def call_adapter():
        first_text = "".join([chunk async for chunk in provider.stream(
            instructions="Answer directly.",
            input_text="Check the calendar.",
            model="openai/gpt-oss-20b",
            tools=[TOOL_WIRE],
            trace=first_trace,
        )])
        assert first_text == ""
        assert provider.last_tool_calls == [{
            "id": "call_1",
            "type": "function",
            "name": "lookup_note",
            "arguments": {"title": "calendar"},
            "raw_arguments": '{"title":"calendar"}',
        }]
        messages = [
            {"role": "system", "content": "Answer directly."},
            {"role": "user", "content": "Check the calendar."},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "lookup_note", "arguments": '{"title":"calendar"}'},
            }]},
            {"role": "tool", "tool_call_id": "call_1", "name": "lookup_note", "content": "Team Sync at 3pm"},
        ]
        return "".join([chunk async for chunk in provider.stream(
            instructions="Answer directly.",
            input_text="Check the calendar.",
            model="openai/gpt-oss-20b",
            tools=None,
            messages=messages,
            trace=second_trace,
        )])

    assert asyncio.run(call_adapter()) == "Team Sync is at 3pm."
    assert first_trace == {
        "stream_opened": True,
        "stream_completed": True,
        "stream_cancelled": False,
        "stream_error_type": None,
        "provider_connect_ms": first_trace["provider_connect_ms"],
        "finish_reason": "tool_calls",
        "tool_calls": provider._parse_message_tool_calls([{
            "id": "call_1", "type": "function",
            "function": {"name": "lookup_note", "arguments": '{"title":"calendar"}'},
        }]),
        "response_had_content": False,
        "response_had_tool_calls": True,
        "response_had_reasoning": False,
    }
    assert second_trace["response_had_content"] is True
    assert second_trace["response_had_tool_calls"] is False
    assert second_trace["response_had_reasoning"] is False
    assert "reasoning" not in second_trace


@pytest.mark.parametrize("mode", ("sync", "stream"))
@pytest.mark.parametrize(
    "status,category,retryable,fallback",
    [(404, "model_unavailable", False, True), (429, "rate_limit", True, True),
     (401, "authentication", False, False), (400, "invalid_request", False, False)],
)
def test_real_groq_http_errors_preserve_wrapper_fallback_policy(runtime, mode, status, category, retryable, fallback):
    # Two models using real Groq adapters isolate fallback policy from the
    # other adapters' signature failures. Model identity proves attempt order.
    router = runtime.configure(["groq", "groq"])
    runtime.responses["offline-model-0"] = status
    trace = {}
    request = runtime.request(mode)
    if fallback:
        assert runtime.invoke(mode, request, trace) == ANSWER
        assert trace["final_status"] == "success"
        assert trace["fallback_used"] is True
        assert trace["provider_attempt"] == 2
        assert trace["model"] == "contract-1"
        assert [model for model, _ in runtime.calls] == ["offline-model-0", "offline-model-1"]
    else:
        with pytest.raises(runtime.error) as caught:
            runtime.invoke(mode, request, trace)
        assert caught.value.retryable is False
        assert trace["final_status"] == "unavailable"
        assert trace["final_provider"] is None
        assert [model for model, _ in runtime.calls] == ["offline-model-0"]
    failure = trace["failed_attempts"][0]
    assert failure["provider"] == "groq"
    assert failure["category"] == category
    assert failure["retryable"] is retryable
    assert router.snapshot()["contract-0"]["last_error"] == category
