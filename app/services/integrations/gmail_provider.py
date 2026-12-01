from __future__ import annotations

import base64
from email.message import EmailMessage
from html import unescape
import re
from typing import Any

from app.services.integrations.base_provider import BaseIntegrationProvider
from app.core.config.settings import settings
from app.models.integration import Integration


class GmailProvider(BaseIntegrationProvider):
    id = "gmail"
    name = "Gmail"
    category = "productivity"
    description = "Read inbox metadata, unread email, important email, and labels."
    scopes = ["https://www.googleapis.com/auth/gmail.readonly", "https://www.googleapis.com/auth/gmail.metadata", "https://www.googleapis.com/auth/gmail.compose", "https://www.googleapis.com/auth/gmail.send"]
    auth_url = "https://accounts.google.com/o/oauth2/v2/auth"
    token_url = "https://oauth2.googleapis.com/token"

    @property
    def redirect_uri(self) -> str:
        return settings.google_gmail_oauth_redirect_uri

    def get_metadata(self, integration: Integration | None) -> dict:
        if not integration or integration.status != "connected":
            return {"provider": self.id, "status": "not_connected", "items": []}
        profile = self.google_get(integration, "https://gmail.googleapis.com/gmail/v1/users/me/profile")
        labels_payload = self.google_get(integration, "https://gmail.googleapis.com/gmail/v1/users/me/labels")
        messages = self._message_summaries(integration, query="newer_than:14d", max_results=8)
        if not messages:
            messages = self._message_summaries(integration, max_results=8)
        labels = labels_payload.get("labels", [])
        return {
            "provider": self.id,
            "status": integration.status,
            "account_email": integration.provider_email or profile.get("emailAddress"),
            "permissions": self.permissions,
            "summary": {
                "email": profile.get("emailAddress"),
                "message_count_estimate": profile.get("messagesTotal"),
                "thread_count_estimate": profile.get("threadsTotal"),
                "label_count": len(labels),
                "recent_messages": len(messages),
            },
            "items": messages,
            "messages": messages,
            "labels": [{"id": label.get("id"), "name": label.get("name"), "type": label.get("type")} for label in labels[:20]],
        }

    def list_messages(self, integration: Integration | None, query: str | None = None, max_results: int = 10) -> dict:
        if not integration or integration.status != "connected":
            return {"provider": self.id, "status": "not_connected", "items": []}
        safe_max = max(1, min(int(max_results or 10), 25))
        cleaned_query = self._search_query(query)
        messages = self._message_summaries(integration, query=cleaned_query, max_results=safe_max)
        return {
            "provider": self.id,
            "status": integration.status,
            "account_email": integration.provider_email,
            "query": cleaned_query,
            "items": messages,
            "messages": messages,
        }

    def get_message(self, integration: Integration | None, message_id: str | None = None, query: str | None = None) -> dict:
        if not integration or integration.status != "connected":
            return {"provider": self.id, "status": "not_connected", "content_status": "not_connected"}
        resolved_id = (message_id or "").strip() or None
        matches: list[dict[str, Any]] = []
        if not resolved_id:
            matches = self._message_summaries(integration, query=self._search_query(query), max_results=10)
            if len(matches) != 1:
                return {
                    "provider": self.id,
                    "status": integration.status,
                    "content_status": "not_found" if not matches else "ambiguous",
                    "query": self._search_query(query),
                    "items": matches,
                    "messages": matches,
                    "message": None,
                    "summary": "No matching Gmail message was found." if not matches else "Multiple Gmail messages matched; choose one before I read the body.",
                }
            resolved_id = matches[0].get("id")
        if not resolved_id:
            return {"provider": self.id, "status": integration.status, "content_status": "missing_id", "message": None}

        detail = self.google_get(
            integration,
            f"https://gmail.googleapis.com/gmail/v1/users/me/messages/{resolved_id}",
            {"format": "full"},
        )
        headers = self._headers(detail)
        body = self._extract_body(detail.get("payload") or {})
        content_status = "ok" if body else "empty"
        message = {
            "id": detail.get("id"),
            "thread_id": detail.get("threadId"),
            "from": headers.get("from"),
            "to": headers.get("to"),
            "subject": headers.get("subject") or "(No subject)",
            "date": headers.get("date"),
            "snippet": detail.get("snippet"),
            "body": body[:20000],
            "body_truncated": len(body) > 20000,
        }
        return {
            "provider": self.id,
            "status": integration.status,
            "account_email": integration.provider_email,
            "content_status": content_status,
            "message": message,
            "items": [message],
            "messages": [message],
            "summary": "Read Gmail message body." if body else "Gmail returned the message, but no readable body content was available.",
        }

    def _message_summaries(self, integration: Integration, query: str | None = None, max_results: int = 10) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"maxResults": max(1, min(int(max_results or 10), 25))}
        if query:
            params["q"] = query
        messages_payload = self.google_get(
            integration,
            "https://gmail.googleapis.com/gmail/v1/users/me/messages",
            params,
        )
        messages = []
        for message in messages_payload.get("messages", [])[: params["maxResults"]]:
            detail = self.google_get(
                integration,
                f"https://gmail.googleapis.com/gmail/v1/users/me/messages/{message.get('id')}",
                {"format": "metadata", "metadataHeaders": ["From", "To", "Subject", "Date"]},
            )
            if not detail:
                continue
            headers = self._headers(detail)
            messages.append(
                {
                    "id": detail.get("id"),
                    "thread_id": detail.get("threadId"),
                    "from": headers.get("from"),
                    "to": headers.get("to"),
                    "subject": headers.get("subject") or "(No subject)",
                    "date": headers.get("date"),
                    "snippet": detail.get("snippet"),
                }
            )
        return messages

    def _headers(self, message: dict[str, Any]) -> dict[str, str]:
        return {
            str(header.get("name", "")).lower(): str(header.get("value") or "")
            for header in (message.get("payload", {}).get("headers", []) or [])
        }

    def _extract_body(self, payload: dict[str, Any]) -> str:
        plain_parts: list[str] = []
        html_parts: list[str] = []
        self._collect_body_parts(payload, plain_parts, html_parts)
        if plain_parts:
            return self._normalize_body("\n\n".join(plain_parts))
        if html_parts:
            return self._normalize_body("\n\n".join(self._html_to_text(part) for part in html_parts))
        return ""

    def _collect_body_parts(self, payload: dict[str, Any], plain_parts: list[str], html_parts: list[str]) -> None:
        mime_type = str(payload.get("mimeType") or "").lower()
        body_data = (payload.get("body") or {}).get("data")
        if body_data:
            decoded = self._decode_body_data(str(body_data))
            if decoded:
                if mime_type == "text/plain":
                    plain_parts.append(decoded)
                elif mime_type == "text/html":
                    html_parts.append(decoded)
        for part in payload.get("parts") or []:
            if isinstance(part, dict):
                self._collect_body_parts(part, plain_parts, html_parts)

    def _decode_body_data(self, data: str) -> str:
        try:
            padded = data + ("=" * (-len(data) % 4))
            return base64.urlsafe_b64decode(padded.encode()).decode("utf-8", errors="replace")
        except Exception:
            return ""

    def _html_to_text(self, value: str) -> str:
        value = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", value)
        value = re.sub(r"(?i)<br\s*/?>", "\n", value)
        value = re.sub(r"(?i)</p\s*>", "\n\n", value)
        value = re.sub(r"<[^>]+>", " ", value)
        return unescape(value)

    def _normalize_body(self, value: str) -> str:
        value = value.replace("\r\n", "\n").replace("\r", "\n")
        value = re.sub(r"[ \t]+", " ", value)
        value = re.sub(r"\n{3,}", "\n\n", value)
        return value.strip()

    def _search_query(self, query: str | None) -> str | None:
        cleaned = re.sub(
            r"\b(?:gmail|email|emails|inbox|message|messages|mail|check|show|list|latest|recent|read|open|summarize|summary|what|does|say|my|me|please|ok)\b",
            " ",
            str(query or ""),
            flags=re.I,
        )
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" .?!:\"'")
        return cleaned or None

    @staticmethod
    def _raw_message(to: str, subject: str, body: str, *, in_reply_to: str | None = None, attachment_bytes: bytes | None = None, attachment_filename: str | None = None) -> str:
        message = EmailMessage()
        message["To"], message["Subject"] = to, subject
        if in_reply_to:
            message["In-Reply-To"] = in_reply_to
            message["References"] = in_reply_to
        message.set_content(body)
        if attachment_bytes and attachment_filename:
            maintype, subtype = "application", "octet-stream"
            if attachment_filename.endswith(".pdf"):
                maintype, subtype = "application", "pdf"
            elif attachment_filename.endswith((".docx", ".doc")):
                maintype, subtype = "application", "vnd.openxmlformats-officedocument.wordprocessingml.document"
            elif attachment_filename.endswith((".pptx", ".ppt")):
                maintype, subtype = "application", "vnd.openxmlformats-officedocument.presentationml.presentation"
            message.add_attachment(attachment_bytes, maintype=maintype, subtype=subtype, filename=attachment_filename)
        return base64.urlsafe_b64encode(message.as_bytes()).decode().rstrip("=")

    def create_draft(self, integration: Integration, *, to: str, subject: str, body: str, thread_id: str | None = None, in_reply_to: str | None = None) -> dict:
        payload = {"message": {"raw": self._raw_message(to, subject, body, in_reply_to=in_reply_to)}}
        if thread_id:
            payload["message"]["threadId"] = thread_id
        return self.google_request(integration, "POST", "https://gmail.googleapis.com/gmail/v1/users/me/drafts", payload=payload)

    def update_draft(self, integration: Integration, draft_id: str, *, to: str, subject: str, body: str, attachment_bytes: bytes | None = None, attachment_filename: str | None = None) -> dict:
        return self.google_request(integration, "PUT", f"https://gmail.googleapis.com/gmail/v1/users/me/drafts/{draft_id}", payload={"message": {"raw": self._raw_message(to, subject, body, attachment_bytes=attachment_bytes, attachment_filename=attachment_filename)}})

    def send_draft(self, integration: Integration, draft_id: str) -> dict:
        return self.google_request(integration, "POST", "https://gmail.googleapis.com/gmail/v1/users/me/drafts/send", payload={"id": draft_id})
