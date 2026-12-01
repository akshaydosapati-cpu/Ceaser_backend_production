import os

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.database.base import Base
from app.models.integration import Integration
from app.services.integrations.integration_execution_engine import IntegrationExecutionEngine
from app.services.integrations.provider_registry import ProviderRegistry


os.environ["DATABASE_URL"] = "sqlite://"
os.environ["GEMINI_API_KEY"] = ""


engine = create_engine(
    "sqlite://",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)

Base.metadata.create_all(bind=engine)


def make_db() -> Session:
    return TestingSessionLocal()


def test_calendar_find_event_dispatches_to_configured_find_events(monkeypatch: pytest.MonkeyPatch) -> None:
    """calendar.find_event must dispatch to the configured provider method (find_events)."""

    called = {"find_events": 0}

    class StubGoogleCalendarProvider:
        id = "google-calendar"
        name = "Google Calendar"

        def find_events(self, integration: Integration, query: str | None = None) -> dict:
            called["find_events"] += 1
            return {"provider": self.id, "status": "connected", "items": [], "query": query}

    stub = StubGoogleCalendarProvider()

    def get_stub(_self: ProviderRegistry, provider_id: str):
        assert provider_id == "google-calendar"
        return stub

    monkeypatch.setattr(ProviderRegistry, "get", get_stub, raising=True)

    db = make_db()
    try:
        user_id = "user-1"
        db.add(
            Integration(
                user_id=user_id,
                provider="google-calendar",
                provider_email="calendar@example.com",
                status="connected",
                metadata_json={},
            )
        )
        db.commit()

        engine = IntegrationExecutionEngine(db)
        result = engine.execute(
            user_id=user_id,
            provider="google-calendar",
            capability="calendar.find_event",
            arguments={},
        )

        assert result.status == "completed"
        assert called["find_events"] == 1
    finally:
        db.close()


def test_unknown_capability_fails_safely(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unknown capabilities must fail with a controlled unsupported result."""

    class StubGoogleCalendarProvider:
        id = "google-calendar"
        name = "Google Calendar"

        def get_metadata(self, integration: Integration) -> dict:
            return {"provider": self.id, "status": "connected", "items": []}

    stub = StubGoogleCalendarProvider()

    def get_stub(_self: ProviderRegistry, provider_id: str):
        assert provider_id == "google-calendar"
        return stub

    monkeypatch.setattr(ProviderRegistry, "get", get_stub, raising=True)

    db = make_db()
    try:
        user_id = "user-2"
        db.add(
            Integration(
                user_id=user_id,
                provider="google-calendar",
                provider_email="calendar@example.com",
                status="connected",
                metadata_json={},
            )
        )
        db.commit()

        engine = IntegrationExecutionEngine(db)
        result = engine.execute(
            user_id=user_id,
            provider="google-calendar",
            capability="calendar.this_capability_does_not_exist",
            arguments={},
        )

        assert result.status == "unsupported"
        assert "Unknown capability" in result.summary
    finally:
        db.close()


def test_missing_provider_method_produces_controlled_unsupported(monkeypatch: pytest.MonkeyPatch) -> None:
    """If the configured provider method does not exist, return a controlled unsupported result."""

    class StubGoogleCalendarProviderMissingMethod:
        id = "google-calendar"
        name = "Google Calendar"

    stub = StubGoogleCalendarProviderMissingMethod()

    def get_stub(_self: ProviderRegistry, provider_id: str):
        assert provider_id == "google-calendar"
        return stub

    monkeypatch.setattr(ProviderRegistry, "get", get_stub, raising=True)

    db = make_db()
    try:
        user_id = "user-3"
        db.add(
            Integration(
                user_id=user_id,
                provider="google-calendar",
                provider_email="calendar@example.com",
                status="connected",
                metadata_json={},
            )
        )
        db.commit()

        # calendar.create_event is configured to dispatch to provider method "create_event".
        result = IntegrationExecutionEngine(db).execute(
            user_id=user_id,
            provider="google-calendar",
            capability="calendar.create_event",
            arguments={},
        )

        assert result.status == "unsupported"
        assert "does not support this action yet" in result.summary
    finally:
        db.close()


def test_non_calendar_capability_dispatches_correctly(monkeypatch: pytest.MonkeyPatch) -> None:
    """At least one non-Calendar capability still dispatches to its configured provider method."""

    class StubGitHubProvider:
        id = "github"
        name = "GitHub"

        def list_repositories(self, integration: Integration) -> dict:
            return {"repositories": [{"id": "r1"}]}

    stub = StubGitHubProvider()

    def get_stub(_self: ProviderRegistry, provider_id: str):
        assert provider_id == "github"
        return stub

    monkeypatch.setattr(ProviderRegistry, "get", get_stub, raising=True)

    db = make_db()
    try:
        user_id = "user-4"
        db.add(
            Integration(
                user_id=user_id,
                provider="github",
                provider_email="github@example.com",
                status="connected",
                metadata_json={},
            )
        )
        db.commit()

        result = IntegrationExecutionEngine(db).execute(
            user_id=user_id,
            provider="github",
            capability="github.list_repositories",
            arguments={},
        )

        assert result.status == "completed"
        assert result.summary == "Found 1 visible repositories."
    finally:
        db.close()
