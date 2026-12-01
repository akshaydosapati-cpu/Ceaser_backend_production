from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import re
from typing import Any
from uuid import uuid4


ORDINAL_WORDS = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
}


@dataclass(frozen=True)
class ResolvedIntegrationReference:
    result_set: dict[str, Any]
    item: dict[str, Any]
    index: int


def build_result_set(*, provider: str, capability: str, data: dict[str, Any], account_email: str | None = None) -> dict[str, Any]:
    items = _extract_items(provider, capability, data)
    if not items:
        return {}
    return {
        "id": f"irs_{uuid4().hex[:12]}",
        "provider": provider,
        "capability": capability,
        "account_email": account_email or data.get("account_email"),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "items": items[:30],
    }


def latest_result_sets(conversation_messages: list[Any], *, provider: str | None = None, limit: int = 8) -> list[dict[str, Any]]:
    sets: list[dict[str, Any]] = []
    for message in reversed(conversation_messages or []):
        metadata = getattr(message, "extra_metadata", None) or {}
        if not isinstance(metadata, dict):
            continue
        candidates = metadata.get("integration_result_sets") or []
        if not isinstance(candidates, list):
            continue
        for result_set in reversed(candidates):
            if not isinstance(result_set, dict):
                continue
            if provider and result_set.get("provider") != provider:
                continue
            sets.append(result_set)
            if len(sets) >= limit:
                return sets
    return sets


def resolve_reference(message: str, result_sets: list[dict[str, Any]], *, provider: str | None = None) -> ResolvedIntegrationReference | None:
    text = message.lower()
    sets = [item for item in result_sets if not provider or item.get("provider") == provider]
    if not sets:
        return None

    ordinal = _ordinal_from_text(text)
    if ordinal:
        first_set = sets[0]
        items = first_set.get("items") or []
        if 1 <= ordinal <= len(items):
            return ResolvedIntegrationReference(result_set=first_set, item=items[ordinal - 1], index=ordinal)
        return None

    named = _named_match(text, sets)
    if named:
        return named

    if re.search(r"\b(?:it|that|this|same|the one|that file|that document|that page|that repo|that repository|that email)\b", text):
        first_set = sets[0]
        items = first_set.get("items") or []
        if len(items) == 1:
            return ResolvedIntegrationReference(result_set=first_set, item=items[0], index=1)

    return None


def _ordinal_from_text(text: str) -> int | None:
    for word, value in ORDINAL_WORDS.items():
        if re.search(rf"\b{word}\b", text):
            return value
    numeric = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\b", text)
    if numeric:
        value = int(numeric.group(1))
        if 1 <= value <= 30:
            return value
    return None


def _named_match(text: str, sets: list[dict[str, Any]]) -> ResolvedIntegrationReference | None:
    best: tuple[int, dict[str, Any], dict[str, Any], int] | None = None
    query_tokens = {token for token in re.findall(r"[a-z0-9]+", text) if len(token) >= 3}
    if not query_tokens:
        return None
    tied = False
    for result_set in sets:
        for index, item in enumerate(result_set.get("items") or [], start=1):
            haystack = " ".join(str(item.get(key) or "") for key in (
                "title", "name", "subject", "from", "email", "filename", "full_name", "mime_type", "sender", "course", "list"
            )).lower()
            compact = set(re.findall(r"[a-z0-9]+", haystack))
            score = len(query_tokens & compact)
            if not score:
                continue
            if not best or score > best[0]:
                best = (score, result_set, item, index)
                tied = False
            elif score == best[0]:
                tied = True
    if not best or tied:
        return None
    return ResolvedIntegrationReference(result_set=best[1], item=best[2], index=best[3])


def _extract_items(provider: str, capability: str, data: dict[str, Any]) -> list[dict[str, Any]]:
    if provider == "gmail":
        raw_items = data.get("items") or data.get("messages") or []
        return [_email_ref(item) for item in raw_items if isinstance(item, dict)]
    if provider == "google-drive":
        return [_file_ref(item) for item in (data.get("items") or data.get("files") or []) if isinstance(item, dict)]
    if provider == "google-calendar":
        return [_event_ref(item) for item in (data.get("items") or data.get("events") or []) if isinstance(item, dict)]
    if provider == "google-tasks":
        return [_task_ref(item) for item in (data.get("items") or data.get("tasks") or []) if isinstance(item, dict)]
    if provider == "notion":
        for key, kind in (("tasks", "notion_task"), ("pages", "notion_page"), ("databases", "notion_database"), ("members", "notion_member")):
            if data.get(key):
                return [_generic_ref(item, kind) for item in data.get(key) if isinstance(item, dict)]
    if provider == "github":
        for key, kind in (("repositories", "github_repository"), ("commits", "github_commit"), ("issues", "github_issue"), ("pull_requests", "github_pull_request")):
            if data.get(key):
                return [_generic_ref(item, kind) for item in data.get(key) if isinstance(item, dict)]
        if isinstance(data.get("repository"), dict):
            return [_generic_ref(data["repository"], "github_repository")]
    if provider == "google-classroom":
        raw_items = data.get("courses") or data.get("items") or []
        return [_generic_ref(item, "classroom_item") for item in raw_items if isinstance(item, dict)]
    return []


def _email_ref(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "email",
        "id": item.get("id"),
        "thread_id": item.get("thread_id") or item.get("threadId"),
        "subject": item.get("subject") or "(No subject)",
        "title": item.get("subject") or "(No subject)",
        "from": item.get("from"),
        "date": item.get("date"),
        "snippet": item.get("snippet"),
    }


def _file_ref(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "drive_file",
        "id": item.get("id"),
        "name": item.get("name"),
        "title": item.get("name"),
        "mime_type": item.get("mime_type") or item.get("mimeType"),
        "modified_time": item.get("modified_time") or item.get("modifiedTime"),
        "link": item.get("link") or item.get("webViewLink"),
    }


def _event_ref(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "calendar_event",
        "id": item.get("id"),
        "title": item.get("title") or item.get("summary") or "Untitled event",
        "start": item.get("start"),
        "end": item.get("end"),
        "calendar_id": item.get("calendar_id"),
        "location": item.get("location"),
    }


def _task_ref(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "google_task",
        "id": item.get("id"),
        "title": item.get("title") or "Untitled task",
        "status": item.get("status"),
        "due": item.get("due"),
        "list": item.get("list"),
    }


def _generic_ref(item: dict[str, Any], kind: str) -> dict[str, Any]:
    title = item.get("title") or item.get("name") or item.get("full_name") or item.get("message") or item.get("sha") or "Untitled"
    return {
        "type": kind,
        "id": item.get("id") or item.get("full_name") or item.get("sha") or item.get("number"),
        "title": title,
        "name": item.get("name"),
        "full_name": item.get("full_name"),
        "url": item.get("url"),
        "course": item.get("course"),
        "status": item.get("status") or item.get("state"),
    }
