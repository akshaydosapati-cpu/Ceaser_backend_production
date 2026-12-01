import base64
import os

os.environ["DATABASE_URL"] = "sqlite://"
os.environ["GEMINI_API_KEY"] = ""

from app.models.integration import Integration
from app.services.integrations.gmail_provider import GmailProvider
from app.services.integrations.google_calendar_provider import GoogleCalendarProvider
from app.services.integrations.google_drive_provider import GoogleDriveProvider
from app.services.integrations.integration_intent_resolver import IntegrationIntentResolver
from app.services.integrations.integration_reference_store import build_result_set, resolve_reference
from app.services.orchestrator.knowledge_router import KnowledgeRoute, KnowledgeRouter


def connected(provider: str = "gmail") -> Integration:
    return Integration(
        user_id="user-1",
        provider=provider,
        provider_email=f"{provider}@example.com",
        status="connected",
        access_token="token",
        metadata_json={},
    )


def gmail_body_payload(text: str) -> dict:
    encoded = base64.urlsafe_b64encode(text.encode()).decode().rstrip("=")
    return {
        "id": "msg-1",
        "threadId": "thread-1",
        "snippet": "snippet",
        "payload": {
            "headers": [
                {"name": "From", "value": "sender@example.com"},
                {"name": "To", "value": "me@example.com"},
                {"name": "Subject", "value": "Roadmap update"},
                {"name": "Date", "value": "Tue, 13 Oct 2026 09:00:00 +0000"},
            ],
            "parts": [
                {"mimeType": "text/plain", "body": {"data": encoded}},
            ],
        },
    }


def gmail_html_payload(html: str) -> dict:
    encoded = base64.urlsafe_b64encode(html.encode()).decode().rstrip("=")
    payload = gmail_body_payload("")
    payload["payload"]["parts"] = [{"mimeType": "text/html", "body": {"data": encoded}}]
    return payload


def test_gmail_get_message_decodes_plain_mime_body(monkeypatch):
    provider = GmailProvider()

    def fake_google_get(_integration, url, params=None):
        assert params == {"format": "full"}
        assert url.endswith("/msg-1")
        return gmail_body_payload("Full body content from Gmail")

    monkeypatch.setattr(provider, "google_get", fake_google_get)
    result = provider.get_message(connected("gmail"), message_id="msg-1")
    assert result["content_status"] == "ok"
    assert result["message"]["subject"] == "Roadmap update"
    assert result["message"]["body"] == "Full body content from Gmail"


def test_gmail_get_message_falls_back_to_html_body(monkeypatch):
    provider = GmailProvider()

    def fake_google_get(_integration, url, params=None):
        assert params == {"format": "full"}
        assert url.endswith("/msg-1")
        return gmail_html_payload("<p>Hello<br>from <b>HTML</b></p>")

    monkeypatch.setattr(provider, "google_get", fake_google_get)
    result = provider.get_message(connected("gmail"), message_id="msg-1")
    assert result["content_status"] == "ok"
    assert "Hello" in result["message"]["body"]
    assert "from HTML" in result["message"]["body"]


def test_gmail_get_message_requires_unique_query_match(monkeypatch):
    provider = GmailProvider()
    monkeypatch.setattr(
        provider,
        "_message_summaries",
        lambda _integration, query=None, max_results=10: [
            {"id": "msg-1", "subject": "One"},
            {"id": "msg-2", "subject": "Two"},
        ],
    )
    result = provider.get_message(connected("gmail"), query="roadmap")
    assert result["content_status"] == "ambiguous"
    assert len(result["messages"]) == 2


def test_gmail_list_messages_does_not_fallback_to_unfiltered_results(monkeypatch):
    provider = GmailProvider()
    calls = []

    def fake_message_summaries(_integration, query=None, max_results=10):
        calls.append(query)
        return []

    monkeypatch.setattr(provider, "_message_summaries", fake_message_summaries)
    result = provider.list_messages(connected("gmail"), query="roadmap")
    assert calls == ["roadmap"]
    assert result["messages"] == []


def test_drive_search_uses_query_in_drive_q(monkeypatch):
    provider = GoogleDriveProvider()
    captured = {}

    def fake_google_get(_integration, url, params=None):
        captured["url"] = url
        captured["params"] = params
        return {"files": [{"id": "file-1", "name": "Roadmap", "mimeType": "text/plain"}]}

    monkeypatch.setattr(provider, "google_get", fake_google_get)
    result = provider.search_files(connected("google-drive"), query="roadmap")
    assert "name contains 'roadmap'" in captured["params"]["q"]
    assert result["files"][0]["name"] == "Roadmap"


def test_drive_get_file_content_downloads_text_file(monkeypatch):
    provider = GoogleDriveProvider()
    monkeypatch.setattr(provider, "_file_metadata", lambda _integration, _file_id: {"id": "file-1", "name": "notes.txt", "mime_type": "text/plain"})
    monkeypatch.setattr(provider, "_download_text", lambda _integration, _url, params=None: "Drive file body")
    result = provider.get_file_content(connected("google-drive"), file_id="file-1")
    assert result["content_status"] == "ok"
    assert result["content"] == "Drive file body"
    assert result["file"]["name"] == "notes.txt"


def test_drive_get_file_content_requires_unique_query_match(monkeypatch):
    provider = GoogleDriveProvider()
    monkeypatch.setattr(
        provider,
        "_search",
        lambda _integration, query, max_results: [
            {"id": "file-1", "name": "One", "mime_type": "text/plain"},
            {"id": "file-2", "name": "Two", "mime_type": "text/plain"},
        ],
    )
    result = provider.get_file_content(connected("google-drive"), query="roadmap")
    assert result["content_status"] == "ambiguous"
    assert len(result["files"]) == 2


def test_calendar_find_events_passes_query_and_range(monkeypatch):
    provider = GoogleCalendarProvider()
    calls = []

    def fake_google_get(_integration, url, params=None):
        calls.append({"url": url, "params": params})
        if url.endswith("/calendarList"):
            return {"items": [{"id": "primary", "summary": "Main", "primary": True}]}
        return {
            "items": [
                {
                    "id": "event-1",
                    "summary": "Planning meeting",
                    "start": {"dateTime": "2026-10-13T10:00:00Z"},
                    "end": {"dateTime": "2026-10-13T10:30:00Z"},
                }
            ]
        }

    monkeypatch.setattr(provider, "google_get", fake_google_get)
    result = provider.find_events(
        connected("google-calendar"),
        query="planning",
        time_min="2026-10-13T00:00:00Z",
        time_max="2026-10-14T00:00:00Z",
    )
    event_call = calls[1]
    assert event_call["params"]["q"] == "planning"
    assert event_call["params"]["timeMin"].startswith("2026-10-13T00:00:00")
    assert result["events"][0]["title"] == "Planning meeting"


def test_resolver_selects_google_tasks_not_notion_for_google_tasks():
    intent = IntegrationIntentResolver().resolve("OK check my Google Tasks")
    assert intent is not None
    assert intent.provider == "google-tasks"
    assert intent.capability == "tasks.read_tasks"


def test_router_keeps_open_ordinal_follow_up_on_integration_path():
    decision = KnowledgeRouter().classify(
        message="open the second file",
        has_attached_files=False,
        is_follow_up=True,
    )
    assert decision.route is KnowledgeRoute.INTEGRATION


def test_reference_store_resolves_ordinal_but_not_ambiguous_pronoun():
    result_set = build_result_set(
        provider="google-drive",
        capability="drive.search_files",
        data={"files": [{"id": "file-1", "name": "One"}, {"id": "file-2", "name": "Two"}]},
    )
    ordinal = resolve_reference("read the second file", [result_set], provider="google-drive")
    pronoun = resolve_reference("read it", [result_set], provider="google-drive")
    assert ordinal is not None
    assert ordinal.item["id"] == "file-2"
    assert pronoun is None


def test_reference_store_ordinal_uses_most_recent_result_set_only():
    recent = build_result_set(
        provider="google-drive",
        capability="drive.search_files",
        data={"files": [{"id": "recent-1", "name": "Only recent"}]},
    )
    older = build_result_set(
        provider="google-drive",
        capability="drive.search_files",
        data={"files": [{"id": "old-1", "name": "Old one"}, {"id": "old-2", "name": "Old two"}]},
    )
    assert resolve_reference("read the second file", [recent, older], provider="google-drive") is None


def test_reference_store_rejects_tied_named_matches():
    result_set = build_result_set(
        provider="google-drive",
        capability="drive.search_files",
        data={"files": [{"id": "file-1", "name": "Roadmap draft"}, {"id": "file-2", "name": "Roadmap final"}]},
    )
    assert resolve_reference("read roadmap", [result_set], provider="google-drive") is None
