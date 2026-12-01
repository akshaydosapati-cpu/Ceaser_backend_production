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
from app.services.integrations.integration_execution_engine import IntegrationExecutionEngine
from app.services.integrations.integration_tool_service import CAPABILITY_DEFINITIONS, IntegrationToolService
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


PROVIDER_CAPABILITIES = {
    "gmail": ["email.read_emails", "email.get_message", "email.create_draft", "email.update_draft", "email.reply_draft", "email.send"],
    "google-calendar": ["calendar.create_event", "calendar.update_event", "calendar.find_event"],
    "google-drive": ["drive.search_files", "drive.get_file_content"],
    "google-tasks": ["tasks.read_tasks"],
    "google-classroom": ["classroom.read_courses"],
    "notion": ["notion.search_pages", "notion.list_pages", "notion.list_databases", "notion.list_tasks", "notion.create_task", "notion.list_members"],
    "github": [
        "github.list_repositories",
        "github.resolve_repository",
        "github.summarize_repositories",
        "github.get_readme",
        "github.list_commits",
        "github.list_issues",
        "github.list_pull_requests",
        "github.create_repository",
    ],
}


def add_integration(db: Session, user_id: str, provider: str) -> None:
    db.add(
        Integration(
            user_id=user_id,
            provider=provider,
            provider_email=f"{provider}@example.com",
            status="connected",
            access_token="token",
            metadata_json={},
        )
    )
    db.commit()


class LifecycleProviderStub:
    def __init__(self, provider_id: str, calls: list[dict[str, Any]]):
        self.id = provider_id
        self.name = provider_id
        self.calls = calls

    def get_metadata(self, integration: Integration) -> dict:
        self.calls.append({"provider": self.id, "method": "get_metadata", "user_id": integration.user_id})
        return {"items": [{"title": f"{self.id} metadata"}], "users": [{"name": "User"}]}

    def list_messages(self, integration: Integration, query: str | None = None, **kwargs: object) -> dict:
        self.calls.append({"provider": self.id, "method": "list_messages", "user_id": integration.user_id, "query": query, **kwargs})
        return {"messages": [{"subject": query or "message"}], "items": [{"subject": query or "message"}]}

    def get_message(self, integration: Integration, message_id: str | None = None, query: str | None = None, **kwargs: object) -> dict:
        self.calls.append({"provider": self.id, "method": "get_message", "user_id": integration.user_id, "message_id": message_id, "query": query, **kwargs})
        return {"message": {"id": message_id or "msg-1", "body": "body"}, "items": [{"id": message_id or "msg-1"}]}

    def create_draft(self, integration: Integration, *, to: str = "", subject: str = "", body: str = "", **kwargs: object) -> dict:
        self.calls.append({"provider": self.id, "method": "create_draft", "user_id": integration.user_id, "to": to, "subject": subject, "body": body, **kwargs})
        return {"draft": {"id": "draft-1", "to": to, "subject": subject, "body": body}}

    def update_draft(self, integration: Integration, draft_id: str | None = None, *, to: str = "", subject: str = "", body: str = "", **kwargs: object) -> dict:
        self.calls.append({"provider": self.id, "method": "update_draft", "user_id": integration.user_id, "draft_id": draft_id, "to": to, "subject": subject, "body": body, **kwargs})
        return {"draft": {"id": draft_id or "draft-1", "updated": True}}

    def send_draft(self, integration: Integration, draft_id: str | None = None) -> dict:
        self.calls.append({"provider": self.id, "method": "send_draft", "user_id": integration.user_id, "draft_id": draft_id})
        return {"sent": True, "draft_id": draft_id}

    def create_event(self, integration: Integration, event: dict | None = None, **kwargs: object) -> dict:
        self.calls.append({"provider": self.id, "method": "create_event", "user_id": integration.user_id, "event": event, **kwargs})
        return {"event": event or kwargs or {"summary": "created"}}

    def update_event(self, integration: Integration, event_id: str | None = None, event: dict | None = None, **kwargs: object) -> dict:
        self.calls.append({"provider": self.id, "method": "update_event", "user_id": integration.user_id, "event_id": event_id, "event": event, **kwargs})
        return {"event": event or kwargs or {"summary": "updated"}}

    def find_events(self, integration: Integration, query: str | None = None, **kwargs: object) -> dict:
        self.calls.append({"provider": self.id, "method": "find_events", "user_id": integration.user_id, "query": query, **kwargs})
        return {"events": [{"title": query or "event"}], "items": [{"title": query or "event"}]}

    def search_files(self, integration: Integration, query: str | None = None, **kwargs: object) -> dict:
        self.calls.append({"provider": self.id, "method": "search_files", "user_id": integration.user_id, "query": query, **kwargs})
        return {"files": [{"name": query or "file"}], "items": [{"name": query or "file"}]}

    def get_file_content(self, integration: Integration, file_id: str | None = None, file_name: str | None = None, query: str | None = None, **kwargs: object) -> dict:
        self.calls.append({"provider": self.id, "method": "get_file_content", "user_id": integration.user_id, "file_id": file_id, "file_name": file_name, "query": query, **kwargs})
        return {"file": {"id": file_id or "file-1", "name": file_name or query or "file"}, "content": "file content", "items": [{"id": file_id or "file-1"}]}

    def search_pages(self, integration: Integration, query: str | None = None, **kwargs: object) -> dict:
        self.calls.append({"provider": self.id, "method": "search_pages", "user_id": integration.user_id, "query": query, **kwargs})
        return {"pages": [{"title": query or "page"}]}

    def list_pages(self, integration: Integration, query: str | None = None, **kwargs: object) -> dict:
        self.calls.append({"provider": self.id, "method": "list_pages", "user_id": integration.user_id, "query": query, **kwargs})
        return {"pages": [{"title": "page"}]}

    def list_databases(self, integration: Integration, query: str | None = None, **kwargs: object) -> dict:
        self.calls.append({"provider": self.id, "method": "list_databases", "user_id": integration.user_id, "query": query, **kwargs})
        return {"databases": [{"title": "db"}]}

    def create_task(self, integration: Integration, task_title: str | None = None, **kwargs: object) -> dict:
        self.calls.append({"provider": self.id, "method": "create_task", "user_id": integration.user_id, "task_title": task_title, **kwargs})
        return {"task": {"title": task_title or "task"}}

    def list_tasks(self, integration: Integration, query: str | None = None, **kwargs: object) -> dict:
        self.calls.append({"provider": self.id, "method": "list_tasks", "user_id": integration.user_id, "query": query, **kwargs})
        return {"tasks": [{"title": query or "task"}]}

    def list_members(self, integration: Integration, **kwargs: object) -> dict:
        self.calls.append({"provider": self.id, "method": "list_members", "user_id": integration.user_id, **kwargs})
        return {"members": [{"name": "User"}]}

    def list_repositories(self, integration: Integration, repository_query: str | None = None, **kwargs: object) -> dict:
        self.calls.append({"provider": self.id, "method": "list_repositories", "user_id": integration.user_id, "repository_query": repository_query, **kwargs})
        return {"repositories": [{"full_name": repository_query or "org/repo"}]}

    def resolve_repository(self, integration: Integration, repository_query: str | None = None, **kwargs: object) -> dict:
        self.calls.append({"provider": self.id, "method": "resolve_repository", "user_id": integration.user_id, "repository_query": repository_query, **kwargs})
        return {"repositories": [{"full_name": repository_query or "org/repo"}]}

    def summarize_repositories(self, integration: Integration, repository_query: str | None = None, **kwargs: object) -> dict:
        self.calls.append({"provider": self.id, "method": "summarize_repositories", "user_id": integration.user_id, "repository_query": repository_query, **kwargs})
        return {"repositories": [{"full_name": repository_query or "org/repo"}]}

    def get_readme(self, integration: Integration, repository_query: str | None = None, **kwargs: object) -> dict:
        self.calls.append({"provider": self.id, "method": "get_readme", "user_id": integration.user_id, "repository_query": repository_query, **kwargs})
        return {"repository": {"full_name": repository_query or "org/repo"}, "readme": "README"}

    def list_commits(self, integration: Integration, repository_query: str | None = None, **kwargs: object) -> dict:
        self.calls.append({"provider": self.id, "method": "list_commits", "user_id": integration.user_id, "repository_query": repository_query, **kwargs})
        return {"commits": [{"sha": "abc"}]}

    def list_issues(self, integration: Integration, repository_query: str | None = None, **kwargs: object) -> dict:
        self.calls.append({"provider": self.id, "method": "list_issues", "user_id": integration.user_id, "repository_query": repository_query, **kwargs})
        return {"issues": [{"number": 1}]}

    def list_pull_requests(self, integration: Integration, repository_query: str | None = None, **kwargs: object) -> dict:
        self.calls.append({"provider": self.id, "method": "list_pull_requests", "user_id": integration.user_id, "repository_query": repository_query, **kwargs})
        return {"pull_requests": [{"number": 1}]}

    def create_repository(self, integration: Integration, name: str | None = None, **kwargs: object) -> dict:
        self.calls.append({"provider": self.id, "method": "create_repository", "user_id": integration.user_id, "name": name, **kwargs})
        return {"repository": {"full_name": f"user/{name or 'repo'}"}}


@pytest.mark.parametrize("provider,capabilities", sorted(PROVIDER_CAPABILITIES.items()))
def test_connected_provider_exposes_only_its_authorized_tools(provider: str, capabilities: list[str]) -> None:
    db = make_db()
    try:
        user_id = f"tools-{provider}"
        add_integration(db, user_id, provider)
        service = IntegrationToolService(db)
        tools = service.get_available_tools(user_id)
        exposed = {tool.capability for tool in tools}
        assert exposed == set(capabilities)
        assert all(tool.provider == provider for tool in tools)
        assert all(tool.name for tool in tools)
    finally:
        db.close()


@pytest.mark.parametrize("capability,definition", sorted(CAPABILITY_DEFINITIONS.items()))
def test_every_tool_capability_dispatches_to_configured_provider_method(monkeypatch: pytest.MonkeyPatch, capability: str, definition: tuple[str, str, bool, str]) -> None:
    provider, method, _read_only, _desc = definition
    if capability in {"email.send", "calendar.create_event", "calendar.update_event", "notion.create_task", "github.create_repository"}:
        pytest.skip("confirmation-required write is intentionally blocked before provider dispatch")

    calls: list[dict[str, Any]] = []

    def get_stub(_self: ProviderRegistry, provider_id: str):
        assert provider_id == provider
        return LifecycleProviderStub(provider_id, calls)

    monkeypatch.setattr(ProviderRegistry, "get", get_stub, raising=True)

    db = make_db()
    try:
        user_id = f"dispatch-{provider}-{capability}"
        add_integration(db, user_id, provider)
        tool_name = IntegrationToolService(db)._capability_to_tool_name(capability)
        result = IntegrationToolService(db).execute_tool_call(
            tool_name,
            {
                "request": "Find the repo or page",
                "to": "target@example.com",
                "subject": "Subject",
                "body": "Body",
                "repository_query": "org/repo",
                "query": "project",
                "task_title": "Task title",
                "summary": "Event summary",
                "start": "2026-10-12T10:00:00Z",
                "end": "2026-10-12T11:00:00Z",
            },
            user_id=user_id,
        )
        assert result.success is True, result.error
        assert calls
        assert calls[0]["provider"] == provider
        assert calls[0]["method"] == method
        assert calls[0]["user_id"] == user_id
    finally:
        db.close()


def test_confirmation_required_writes_do_not_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(ProviderRegistry, "get", lambda _self, _pid: LifecycleProviderStub(_pid, calls), raising=True)
    db = make_db()
    try:
        add_integration(db, "confirm-user", "gmail")
        result = IntegrationToolService(db).execute_tool_call("gmail_send", {"draft_id": "draft-1"}, "confirm-user")
        assert result.requires_confirmation is True
        assert result.success is False
        assert calls == []
    finally:
        db.close()


def test_pipeline_multiple_rounds_and_multiple_tool_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    call_count = {"llm": 0}
    executed: list[dict[str, Any]] = []

    def fake_generate_text_sync(*, trace=None, messages=None, **kwargs):
        call_count["llm"] += 1
        if call_count["llm"] == 1:
            trace["tool_calls"] = [
                {"id": "call_drive", "name": "google_drive_search_files", "arguments": {"request": "roadmap"}},
                {"id": "call_tasks", "name": "google_tasks_read_tasks", "arguments": {"request": "open tasks"}},
            ]
            return ""
        if call_count["llm"] == 2:
            assert messages and sum(1 for item in messages if item.get("role") == "tool") == 2
            trace["tool_calls"] = [{"id": "call_gh", "name": "github_list_repositories", "arguments": {"repository_query": "org/repo"}}]
            return ""
        assert messages and sum(1 for item in messages if item.get("role") == "tool") == 3
        trace["tool_calls"] = []
        return "Drive file, task list, and repo summary are ready."

    def fake_execute(self, tool_name, arguments, user_id):
        executed.append({"tool_name": tool_name, "arguments": arguments, "user_id": user_id})
        from app.services.integrations.integration_tool_service import ToolCallResult
        return ToolCallResult(success=True, content=f"result for {tool_name}")

    monkeypatch.setattr("app.services.orchestrator.response_pipeline.generate_text_sync", fake_generate_text_sync, raising=True)
    monkeypatch.setattr(IntegrationToolService, "execute_tool_call", fake_execute, raising=True)

    context = {
        "user_id": "pipeline-user",
        "db": object(),
        "integration_tools": [
            {"type": "function", "function": {"name": "google_drive_search_files", "description": "Search", "parameters": {"type": "object", "properties": {}}}},
            {"type": "function", "function": {"name": "google_tasks_read_tasks", "description": "Tasks", "parameters": {"type": "object", "properties": {}}}},
            {"type": "function", "function": {"name": "github_list_repositories", "description": "Repos", "parameters": {"type": "object", "properties": {}}}},
        ],
    }
    result = ResponsePipeline().generate("Check everything", context)
    assert result == "Drive file, task list, and repo summary are ready."
    assert call_count["llm"] == 3
    assert [item["tool_name"] for item in executed] == ["google_drive_search_files", "google_tasks_read_tasks", "github_list_repositories"]
    assert all(item["user_id"] == "pipeline-user" for item in executed)


def test_duplicate_direct_route_prevents_pipeline_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    """A direct integration result should not enter the generative tool loop."""
    from app.services.orchestrator.orchestrator import CeaserOrchestrator
    from app.services.orchestrator.response_pipeline import ResponsePipeline

    def fail_generate(*args, **kwargs):
        raise AssertionError("response pipeline should not run for direct integration result")

    monkeypatch.setattr(ResponsePipeline, "generate", fail_generate, raising=True)
    db = make_db()
    try:
        orchestrator = CeaserOrchestrator(db)
        monkeypatch.setattr(orchestrator, "_get_conversation", lambda *args, **kwargs: None, raising=True)
        from app.services.orchestrator.knowledge_router import KnowledgeRoute

        monkeypatch.setattr(orchestrator, "_maybe_integration_response", lambda **kwargs: "Direct integration result", raising=True)
        monkeypatch.setattr(orchestrator.knowledge_router, "classify", lambda **kwargs: type("Route", (), {"route": KnowledgeRoute.INTEGRATION, "reason": "test"})(), raising=True)
        response = orchestrator.handle_message(user_id="direct-user", message="show my integrations")
        assert response["response"] == "Direct integration result"
        assert response["contribution_summary"] == "Integration lookup completed."
        assert response["selected_agents"] == ["Alex"]
    finally:
        db.close()
