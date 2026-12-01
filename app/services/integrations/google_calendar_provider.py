from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
import re
from urllib.parse import quote

from app.services.integrations.base_provider import BaseIntegrationProvider
from app.core.config.settings import settings
from app.models.integration import Integration
from app.models.mixins import utc_now


class GoogleCalendarProvider(BaseIntegrationProvider):
    id = "google-calendar"
    name = "Google Calendar"
    category = "productivity"
    description = "Read calendars, events, upcoming schedule, and event details."
    scopes = ["https://www.googleapis.com/auth/calendar.readonly", "https://www.googleapis.com/auth/calendar.events"]
    auth_url = "https://accounts.google.com/o/oauth2/v2/auth"
    token_url = "https://oauth2.googleapis.com/token"

    @property
    def redirect_uri(self) -> str:
        return settings.google_calendar_oauth_redirect_uri

    def get_metadata(self, integration: Integration | None) -> dict:
        if not integration or integration.status != "connected":
            return {"provider": self.id, "status": "not_connected", "items": []}
        now = utc_now()
        result = self.find_events(integration, time_min=now.isoformat(), time_max=(now + timedelta(days=30)).isoformat(), max_results=30)
        events = result.get("items") or []
        calendars = result.get("calendars") or []
        return {
            "provider": self.id,
            "status": integration.status,
            "account_email": integration.provider_email,
            "permissions": self.permissions,
            "summary": {
                "calendar_count": len(calendars),
                "upcoming_events": len(events),
            },
            "items": events,
            "events": events,
            "calendars": calendars,
        }

    def find_events(
        self,
        integration: Integration | None,
        query: str | None = None,
        time_min: str | None = None,
        time_max: str | None = None,
        max_results: int = 50,
        **_kwargs: object,
    ) -> dict:
        if not integration or integration.status != "connected":
            return {"provider": self.id, "status": "not_connected", "items": []}
        calendars_payload = self.google_get(
            integration,
            "https://www.googleapis.com/calendar/v3/users/me/calendarList",
            {"maxResults": 250, "minAccessRole": "reader", "showHidden": "false"},
        )
        calendars = calendars_payload.get("items", [])
        now = utc_now()
        start_bound = self._parse_time(time_min) or self._date_window(query, now)[0]
        end_bound = self._parse_time(time_max) or self._date_window(query, now)[1]
        if end_bound <= start_bound:
            end_bound = start_bound + timedelta(days=1)
        cleaned_query = self._event_query(query)
        safe_max = max(1, min(int(max_results or 50), 100))
        include_holidays = self._include_holiday_calendars(query)
        events: list[dict] = []
        seen: set[tuple[str, str, str]] = set()
        for calendar in calendars:
            calendar_id = calendar.get("id")
            if not calendar_id or calendar.get("deleted") or calendar.get("hidden"):
                continue
            if not include_holidays and self._is_holiday_calendar(calendar):
                continue
            params = {
                "singleEvents": "true",
                "orderBy": "startTime",
                "timeMin": start_bound.isoformat(),
                "timeMax": end_bound.isoformat(),
                "maxResults": safe_max,
            }
            if cleaned_query:
                params["q"] = cleaned_query
            events_payload = self.google_get(
                integration,
                f"https://www.googleapis.com/calendar/v3/calendars/{quote(calendar_id, safe='')}/events",
                params,
            )
            calendar_name = calendar.get("summaryOverride") or calendar.get("summary") or "Calendar"
            for item in events_payload.get("items", []):
                if item.get("status") == "cancelled":
                    continue
                start = item.get("start", {}).get("dateTime") or item.get("start", {}).get("date")
                title = item.get("summary", "Untitled event")
                identity = (str(calendar_id), str(item.get("id") or title), str(start or ""))
                if identity in seen:
                    continue
                seen.add(identity)
                events.append(
                    {
                        "id": item.get("id"),
                        "title": title,
                        "summary": title,
                        "description": item.get("description"),
                        "start": start,
                        "end": item.get("end", {}).get("dateTime") or item.get("end", {}).get("date"),
                        "all_day": bool(item.get("start", {}).get("date")),
                        "location": item.get("location"),
                        "link": item.get("htmlLink"),
                        "calendar_id": calendar_id,
                        "calendar_name": calendar_name,
                        "calendar_primary": bool(calendar.get("primary")),
                    }
                )
        events.sort(key=lambda item: str(item.get("start") or ""))
        events = events[:safe_max]
        return {
            "provider": self.id,
            "status": integration.status,
            "account_email": integration.provider_email,
            "query": cleaned_query,
            "time_min": start_bound.isoformat(),
            "time_max": end_bound.isoformat(),
            "items": events,
            "events": events,
            "calendars": calendars,
        }

    def create_event(self, integration: Integration, event: dict) -> dict:
        return self.google_request(integration, "POST", "https://www.googleapis.com/calendar/v3/calendars/primary/events", payload=event)

    def update_event(self, integration: Integration, event_id: str, event: dict) -> dict:
        return self.google_request(integration, "PATCH", f"https://www.googleapis.com/calendar/v3/calendars/primary/events/{event_id}", payload=event)

    def _parse_time(self, value: str | None) -> datetime | None:
        if not value:
            return None
        text = str(value).strip()
        try:
            if text.endswith("Z"):
                text = text[:-1] + "+00:00"
            parsed = datetime.fromisoformat(text)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.astimezone(timezone.utc)
        except Exception:
            return None

    def _date_window(self, query: str | None, now: datetime) -> tuple[datetime, datetime]:
        text = str(query or "").lower()
        today = now.date()
        if "tomorrow" in text:
            start_date = today + timedelta(days=1)
            start = datetime.combine(start_date, datetime.min.time(), tzinfo=timezone.utc)
            return start, start + timedelta(days=1)
        if "today" in text:
            start = datetime.combine(today, datetime.min.time(), tzinfo=timezone.utc)
            return start, start + timedelta(days=1)
        if "week" in text:
            return now, now + timedelta(days=7)
        return now, now + timedelta(days=30)

    def _include_holiday_calendars(self, query: str | None) -> bool:
        text = str(query or "").lower()
        return bool(re.search(r"\b(?:holiday|holidays|all calendars|every calendar)\b", text))

    def _is_holiday_calendar(self, calendar: dict[str, Any]) -> bool:
        haystack = " ".join(str(calendar.get(key) or "") for key in ("id", "summary", "summaryOverride", "description")).lower()
        return "holiday" in haystack or "#holiday" in haystack

    def _event_query(self, query: str | None) -> str | None:
        cleaned = re.sub(
            r"\b(?:google|calendar|calender|event|events|meeting|meetings|schedule|scheduled|check|show|list|find|what|do|have|my|today|tomorrow|upcoming|next|free|available|am|i|please|ok)\b",
            " ",
            str(query or ""),
            flags=re.I,
        )
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" .?!:\"'")
        return cleaned or None
