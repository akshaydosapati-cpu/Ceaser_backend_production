from __future__ import annotations

from html import unescape
import re
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

from app.services.integrations.base_provider import BaseIntegrationProvider
from app.core.config.settings import settings
from app.models.integration import Integration


GOOGLE_DOC_EXPORTS = {
    "application/vnd.google-apps.document": ("text/plain", "txt"),
    "application/vnd.google-apps.spreadsheet": ("text/csv", "csv"),
    "application/vnd.google-apps.presentation": ("text/plain", "txt"),
}
TEXT_MIME_TYPES = {
    "text/plain",
    "text/markdown",
    "text/csv",
    "application/json",
    "application/xml",
    "text/xml",
    "application/javascript",
    "text/javascript",
    "text/html",
}


class GoogleDriveProvider(BaseIntegrationProvider):
    id = "google-drive"
    name = "Google Drive"
    category = "productivity"
    description = "Read Drive file metadata and supported document content."
    scopes = ["https://www.googleapis.com/auth/drive.readonly", "https://www.googleapis.com/auth/drive.metadata.readonly"]
    auth_url = "https://accounts.google.com/o/oauth2/v2/auth"
    token_url = "https://oauth2.googleapis.com/token"

    @property
    def redirect_uri(self) -> str:
        return settings.google_drive_oauth_redirect_uri

    def get_metadata(self, integration: Integration | None) -> dict:
        if not integration or integration.status != "connected":
            return {"provider": self.id, "status": "not_connected", "items": []}
        files = self._search(integration, query=None, max_results=12)
        return {
            "provider": self.id,
            "status": integration.status,
            "account_email": integration.provider_email,
            "permissions": self.permissions,
            "summary": {
                "recent_files": len(files),
                "document_files": sum(1 for item in files if "document" in str(item.get("mime_type", ""))),
                "spreadsheet_files": sum(1 for item in files if "spreadsheet" in str(item.get("mime_type", ""))),
            },
            "items": files,
            "files": files,
        }

    def search_files(self, integration: Integration | None, query: str | None = None, max_results: int = 10) -> dict:
        if not integration or integration.status != "connected":
            return {"provider": self.id, "status": "not_connected", "items": []}
        safe_max = max(1, min(int(max_results or 10), 25))
        cleaned_query = self._clean_query(query)
        files = self._search(integration, query=cleaned_query, max_results=safe_max)
        return {
            "provider": self.id,
            "status": integration.status,
            "account_email": integration.provider_email,
            "query": cleaned_query,
            "items": files,
            "files": files,
        }

    def get_file_content(
        self,
        integration: Integration | None,
        file_id: str | None = None,
        file_name: str | None = None,
        query: str | None = None,
    ) -> dict:
        if not integration or integration.status != "connected":
            return {"provider": self.id, "status": "not_connected", "content_status": "not_connected"}

        selected: dict[str, Any] | None = None
        matches: list[dict[str, Any]] = []
        if file_id:
            selected = self._file_metadata(integration, file_id)
        else:
            search_query = self._clean_query(file_name or query)
            matches = self._search(integration, query=search_query, max_results=10)
            if len(matches) != 1:
                return {
                    "provider": self.id,
                    "status": integration.status,
                    "content_status": "not_found" if not matches else "ambiguous",
                    "query": search_query,
                    "items": matches,
                    "files": matches,
                    "file": None,
                    "summary": "No matching Drive file was found." if not matches else "Multiple Drive files matched; choose one before I read the file content.",
                }
            selected = matches[0]

        if not selected or not selected.get("id"):
            return {"provider": self.id, "status": integration.status, "content_status": "not_found", "file": None}

        content_result = self._download_readable_content(integration, selected)
        content = content_result.get("content") or ""
        return {
            "provider": self.id,
            "status": integration.status,
            "account_email": integration.provider_email,
            "content_status": content_result.get("status"),
            "file": selected,
            "items": [selected],
            "files": [selected],
            "content": content[:30000],
            "content_truncated": len(content) > 30000,
            "warning": content_result.get("warning"),
            "summary": content_result.get("summary"),
        }

    def _search(self, integration: Integration, query: str | None, max_results: int) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "pageSize": max(1, min(int(max_results or 10), 25)),
            "orderBy": "modifiedTime desc",
            "fields": "files(id,name,mimeType,modifiedTime,webViewLink,size,owners(displayName,emailAddress))",
            "q": "trashed = false",
        }
        if query:
            escaped = query.replace("\\", "\\\\").replace("'", "\\'")
            params["q"] = f"trashed = false and name contains '{escaped}'"
        files_payload = self.google_get(integration, "https://www.googleapis.com/drive/v3/files", params)
        return [self._file_summary(item) for item in files_payload.get("files", [])]

    def _file_metadata(self, integration: Integration, file_id: str) -> dict[str, Any]:
        item = self.google_get(
            integration,
            f"https://www.googleapis.com/drive/v3/files/{quote(file_id, safe='')}",
            {"fields": "id,name,mimeType,modifiedTime,webViewLink,size,owners(displayName,emailAddress)"},
        )
        return self._file_summary(item)

    def _file_summary(self, item: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": item.get("id"),
            "name": item.get("name"),
            "title": item.get("name"),
            "mime_type": item.get("mimeType") or item.get("mime_type"),
            "modified_time": item.get("modifiedTime") or item.get("modified_time"),
            "link": item.get("webViewLink") or item.get("link"),
            "size": item.get("size"),
            "owner": (item.get("owners") or [{}])[0].get("emailAddress") if isinstance(item.get("owners"), list) else item.get("owner"),
        }

    def _download_readable_content(self, integration: Integration, file: dict[str, Any]) -> dict[str, str | None]:
        mime_type = str(file.get("mime_type") or "")
        file_id = str(file.get("id") or "")
        if mime_type in GOOGLE_DOC_EXPORTS:
            export_mime, _extension = GOOGLE_DOC_EXPORTS[mime_type]
            content = self._download_text(
                integration,
                f"https://www.googleapis.com/drive/v3/files/{quote(file_id, safe='')}/export",
                params={"mimeType": export_mime},
            )
            return self._content_response(content, "Read exported Google Drive file content.")
        if mime_type in TEXT_MIME_TYPES:
            content = self._download_text(
                integration,
                f"https://www.googleapis.com/drive/v3/files/{quote(file_id, safe='')}",
                params={"alt": "media"},
            )
            if mime_type == "text/html":
                content = self._html_to_text(content)
            return self._content_response(content, "Read Drive text file content.")
        if mime_type == "application/pdf":
            raw = self._download_bytes(
                integration,
                f"https://www.googleapis.com/drive/v3/files/{quote(file_id, safe='')}",
                params={"alt": "media"},
            )
            content = self._extract_pdf_text(raw, file.get("name") or file_id)
            if content:
                return self._content_response(content, "Extracted readable text from the Drive PDF.")
            return {
                "status": "unsupported",
                "content": "",
                "summary": "Drive returned a PDF, but no readable text could be extracted.",
                "warning": "pdf_text_unavailable",
            }
        return {
            "status": "unsupported",
            "content": "",
            "summary": f"Drive file type {mime_type or 'unknown'} is not supported for content reading yet.",
            "warning": "unsupported_mime_type",
        }

    def _download_text(self, integration: Integration, url: str, params: dict[str, Any] | None = None) -> str:
        data = self._download_bytes(integration, url, params=params)
        return data.decode("utf-8", errors="replace")

    def _download_bytes(self, integration: Integration, url: str, params: dict[str, Any] | None = None) -> bytes:
        with httpx.Client(timeout=30) as client:
            response = client.get(url, params=params or {}, headers={"Authorization": f"Bearer {integration.access_token}"})
            response.raise_for_status()
            return response.content

    def _extract_pdf_text(self, data: bytes, name: str) -> str:
        try:
            from app.services.documents.pdf_reader import PDFReader

            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as handle:
                handle.write(data)
                temp_path = Path(handle.name)
            try:
                return (PDFReader().read(temp_path).content or "").strip()
            finally:
                try:
                    temp_path.unlink(missing_ok=True)
                except Exception:
                    pass
        except Exception:
            return ""

    def _content_response(self, content: str, summary: str) -> dict[str, str | None]:
        normalized = self._normalize_text(content)
        if not normalized:
            return {"status": "empty", "content": "", "summary": "The Drive file was retrieved, but it did not contain readable text.", "warning": "empty_content"}
        return {"status": "ok", "content": normalized, "summary": summary, "warning": None}

    def _clean_query(self, query: str | None) -> str | None:
        cleaned = re.sub(
            r"\b(?:google|drive|file|files|document|documents|doc|docs|sheet|sheets|slides|pdf|check|show|search|find|summarize|summary|read|open|content|contents|the|my|from|what|is|it|please|ok)\b",
            " ",
            str(query or ""),
            flags=re.I,
        )
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" .?!:\"'")
        return cleaned or None

    def _html_to_text(self, value: str) -> str:
        value = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", value)
        value = re.sub(r"(?i)<br\s*/?>", "\n", value)
        value = re.sub(r"(?i)</p\s*>", "\n\n", value)
        value = re.sub(r"<[^>]+>", " ", value)
        return unescape(value)

    def _normalize_text(self, value: str) -> str:
        value = value.replace("\r\n", "\n").replace("\r", "\n")
        value = re.sub(r"[ \t]+", " ", value)
        value = re.sub(r"\n{3,}", "\n\n", value)
        return value.strip()
