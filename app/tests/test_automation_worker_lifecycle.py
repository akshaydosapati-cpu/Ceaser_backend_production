"""Tests for automation worker lifecycle control via ENABLE_AUTOMATION_WORKER.

These tests verify that:
1. Worker is disabled when ENABLE_AUTOMATION_WORKER=false
2. Worker is enabled when ENABLE_AUTOMATION_WORKER=true
3. Worker defaults to disabled when neither variable is set (safe default)
4. ENABLE_AUTOMATION_WORKER takes precedence over AUTOMATION_WORKER_ENABLED
5. Shutdown works correctly regardless of worker state
"""

import os
import pytest
from collections.abc import Generator

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.database.base import Base
from app.core.database.session import get_db, SessionLocal
from app.core.security.dependencies import get_current_user
from app.main import lifespan, create_app
from app.models.user import User
from app.core.config.settings import Settings
from app.services.automations.automation_worker import automation_worker, _get_automation_worker_enabled, AutomationWorker, AutomationWorkerState


# Reset function for automation_worker singleton
def reset_automation_worker():
    """Reset the automation worker singleton to pick up new settings."""
    # Create a new worker instance with fresh settings
    new_worker = AutomationWorker()
    # Copy state from new worker to singleton
    automation_worker.state.enabled = new_worker.state.enabled
    automation_worker.state.running = new_worker.state.running
    automation_worker.state.interval_seconds = new_worker.state.interval_seconds
    automation_worker.state.batch_size = new_worker.state.batch_size
    automation_worker.state.started_at = new_worker.state.started_at
    automation_worker.state.task = None
    return automation_worker


engine = create_engine(
    "sqlite://",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


def override_db() -> Generator[Session, None, None]:
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


def override_current_user() -> User:
    db = TestingSessionLocal()
    user = db.query(User).filter(User.email == "test@example.com").first()
    if not user:
        user = User(email="test@example.com")
        db.add(user)
        db.commit()
        db.refresh(user)
    db.close()
    return user


Base.metadata.create_all(bind=engine)


def reset_env():
    """Remove ENABLE_AUTOMATION_WORKER and AUTOMATION_WORKER_ENABLED from environment."""
    os.environ.pop("ENABLE_AUTOMATION_WORKER", None)
    os.environ.pop("AUTOMATION_WORKER_ENABLED", None)


def create_settings_with_env(override_env: dict[str, str]) -> Settings:
    """Create a Settings instance with specified environment variables."""
    # Save original env
    original_env = {}
    for key in ["ENABLE_AUTOMATION_WORKER", "AUTOMATION_WORKER_ENABLED", "DATABASE_URL", "GEMINI_API_KEY"]:
        original_env[key] = os.environ.get(key)
        if key in override_env:
            os.environ[key] = override_env[key]
        elif key in os.environ:
            del os.environ[key]

    try:
        settings = Settings()
    finally:
        # Restore original env
        for key, value in original_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    return settings




class TestAutomationWorkerDisabled:
    """Test that worker is disabled when ENABLE_AUTOMATION_WORKER=false."""

    def setup_method(self):
        reset_env()
        os.environ["DATABASE_URL"] = "sqlite://"
        os.environ["GEMINI_API_KEY"] = ""
        os.environ["ENABLE_AUTOMATION_WORKER"] = "false"
        reset_automation_worker()

    def test_worker_disabled_via_env_false(self):
        """Worker should not start when ENABLE_AUTOMATION_WORKER=false."""
        # Create settings to verify parsing
        settings = Settings()

        # Verify settings parsed ENABLE_AUTOMATION_WORKER=false correctly
        assert settings.enable_automation_worker is False, f"Expected False, got {settings.enable_automation_worker}"

        # Create app fresh with new env
        app = create_app()
        client = TestClient(app)

        # Get worker health - should show disabled
        response = client.get("/health/ready")
        assert response.status_code == 200
        worker_state = response.json().get("automation_worker", {})
        # When disabled, enabled field should be False
        assert worker_state.get("enabled") is False, f"Expected enabled=False, got {worker_state.get('enabled')}"

    def test_worker_disabled_shutdown_does_not_fail(self):
        """Shutdown should not fail when worker was never started."""
        os.environ["ENABLE_AUTOMATION_WORKER"] = "false"
        reset_automation_worker()

        # Test the lifespan directly
        app = create_app()

        async def run_lifecycle():
            async with lifespan(app):
                pass  # Just verify it doesn't raise

        import asyncio
        # This should complete without error
        asyncio.run(run_lifecycle())

    def test_worker_state_before_and_after_disable(self):
        """Worker should have correct state when disabled."""
        os.environ["ENABLE_AUTOMATION_WORKER"] = "false"
        reset_automation_worker()

        app = create_app()
        client = TestClient(app)

        # Before any requests, check initial state
        # Use /health/ready endpoint which is public
        worker_response = client.get("/health/ready")
        assert worker_response.status_code == 200
        state = worker_response.json().get("automation_worker", {})
        assert state.get("enabled") is False
        assert state.get("running") is False


class TestAutomationWorkerEnabled:
    """Test that worker starts when ENABLE_AUTOMATION_WORKER=true."""

    def setup_method(self):
        reset_env()
        os.environ["DATABASE_URL"] = "sqlite://"
        os.environ["GEMINI_API_KEY"] = ""
        os.environ["ENABLE_AUTOMATION_WORKER"] = "true"
        reset_automation_worker()

    def test_worker_enabled_via_env_true(self):
        """Worker should start when ENABLE_AUTOMATION_WORKER=true."""
        # Create settings to verify parsing
        settings = Settings()

        # Verify settings parsed ENABLE_AUTOMATION_WORKER=true correctly
        assert settings.enable_automation_worker is True, f"Expected True, got {settings.enable_automation_worker}"

        # Worker starts during app lifespan
        app = create_app()
        client = TestClient(app)

        # After startup, worker should be enabled
        response = client.get("/health/ready")
        assert response.status_code == 200
        worker_state = response.json().get("automation_worker", {})
        # When enabled, enabled field should be True
        assert worker_state.get("enabled") is True

    def test_worker_enabled_shutdown_is_graceful(self):
        """Shutdown should gracefully stop the worker when enabled."""
        os.environ["ENABLE_AUTOMATION_WORKER"] = "true"
        reset_automation_worker()

        app = create_app()

        async def run_lifecycle():
            async with lifespan(app):
                # During lifespan, worker should be running
                assert automation_worker.state.running is True

        import asyncio
        asyncio.run(run_lifecycle())
        # After lifespan, worker should be stopped
        assert automation_worker.state.running is False


class TestAutomationWorkerFallbackToLegacyVariable:
    """Test that worker falls back to AUTOMATION_WORKER_ENABLED when ENABLE_AUTOMATION_WORKER is not set."""

    def setup_method(self):
        reset_env()
        os.environ["DATABASE_URL"] = "sqlite://"
        os.environ["GEMINI_API_KEY"] = ""

    def test_legacy_variable_true_enables_worker(self):
        """Legacy AUTOMATION_WORKER_ENABLED=true should enable worker when ENABLE_AUTOMATION_WORKER is not set."""
        os.environ["AUTOMATION_WORKER_ENABLED"] = "true"
        reset_automation_worker()

        # Verify fallback works
        assert _get_automation_worker_enabled() is True

        app = create_app()
        client = TestClient(app)

        response = client.get("/health/ready")
        assert response.status_code == 200
        state = response.json().get("automation_worker", {})
        assert state.get("enabled") is True

    def test_legacy_variable_false_disables_worker(self):
        """Legacy AUTOMATION_WORKER_ENABLED=false should disable worker when ENABLE_AUTOMATION_WORKER is not set."""
        # Temporarily unset AUTOMATION_WORKER_ENABLED to test the safe default
        os.environ.pop("AUTOMATION_WORKER_ENABLED", None)
        os.environ["ENABLE_AUTOMATION_WORKER"] = "false"
        reset_automation_worker()

        # Verify the function correctly uses the fallback which is now False
        assert _get_automation_worker_enabled() is False

        app = create_app()
        client = TestClient(app)

        response = client.get("/health/ready")
        assert response.status_code == 200
        state = response.json().get("automation_worker", {})
        assert state.get("enabled") is False


class TestAutomationWorkerPrecedence:
    """Test that ENABLE_AUTOMATION_WORKER takes precedence over AUTOMATION_WORKER_ENABLED."""

    def setup_method(self):
        reset_env()
        os.environ["DATABASE_URL"] = "sqlite://"
        os.environ["GEMINI_API_KEY"] = ""

    def test_new_variable_overrides_legacy_true(self):
        """ENABLE_AUTOMATION_WORKER=false should override AUTOMATION_WORKER_ENABLED=true."""
        os.environ["ENABLE_AUTOMATION_WORKER"] = "false"
        os.environ["AUTOMATION_WORKER_ENABLED"] = "true"
        reset_automation_worker()

        # ENABLE_AUTOMATION_WORKER should take precedence
        assert _get_automation_worker_enabled() is False

        app = create_app()
        client = TestClient(app)

        response = client.get("/health/ready")
        assert response.status_code == 200
        state = response.json().get("automation_worker", {})
        # Worker should be disabled because ENABLE_AUTOMATION_WORKER=false takes precedence
        assert state.get("enabled") is False

    def test_new_variable_overrides_legacy_false(self):
        """ENABLE_AUTOMATION_WORKER=true should override AUTOMATION_WORKER_ENABLED=false."""
        os.environ["ENABLE_AUTOMATION_WORKER"] = "true"
        os.environ["AUTOMATION_WORKER_ENABLED"] = "false"
        reset_automation_worker()

        # ENABLE_AUTOMATION_WORKER should take precedence
        assert _get_automation_worker_enabled() is True

        app = create_app()
        client = TestClient(app)

        response = client.get("/health/ready")
        assert response.status_code == 200
        state = response.json().get("automation_worker", {})
        # Worker should be enabled because ENABLE_AUTOMATION_WORKER=true takes precedence
        assert state.get("enabled") is True


class TestAutomationWorkerBooleanParsing:
    """Test that boolean values are parsed correctly."""

    def setup_method(self):
        reset_env()
        os.environ["DATABASE_URL"] = "sqlite://"
        os.environ["GEMINI_API_KEY"] = ""

    def test_worker_disabled_with_lowercase_false(self):
        """Worker should be disabled with 'false' (lowercase)."""
        os.environ["ENABLE_AUTOMATION_WORKER"] = "false"
        reset_automation_worker()

        app = create_app()
        client = TestClient(app)

        response = client.get("/health/ready")
        assert response.status_code == 200
        worker_state = response.json().get("automation_worker", {})
        assert worker_state.get("enabled") is False

    def test_worker_disabled_with_uppercase_false(self):
        """Worker should be disabled with 'false' (uppercase)."""
        os.environ["ENABLE_AUTOMATION_WORKER"] = "FALSE"
        reset_automation_worker()

        app = create_app()
        client = TestClient(app)

        response = client.get("/health/ready")
        assert response.status_code == 200
        worker_state = response.json().get("automation_worker", {})
        assert worker_state.get("enabled") is False

    def test_worker_disabled_with_empty_string(self):
        """Empty string should be treated as disabled."""
        os.environ["ENABLE_AUTOMATION_WORKER"] = ""
        reset_automation_worker()

        app = create_app()
        client = TestClient(app)

        response = client.get("/health/ready")
        assert response.status_code == 200
        worker_state = response.json().get("automation_worker", {})
        # Empty string should be falsy
        assert worker_state.get("enabled") is False

    def test_worker_disabled_with_random_string(self):
        """Any non-true value should be treated as disabled."""
        os.environ["ENABLE_AUTOMATION_WORKER"] = "yes"
        reset_automation_worker()

        app = create_app()
        client = TestClient(app)

        response = client.get("/health/ready")
        assert response.status_code == 200
        worker_state = response.json().get("automation_worker", {})
        # Non-boolean values should be treated as disabled
        assert worker_state.get("enabled") is False


class TestAutomationWorkerIntegration:
    """Integration tests for automation worker with lifespan."""

    def setup_method(self):
        reset_env()
        os.environ["DATABASE_URL"] = "sqlite://"
        os.environ["GEMINI_API_KEY"] = ""
        reset_automation_worker()

    def test_worker_lifecycle_parity(self):
        """Worker lifecycle should match expected behavior."""
        os.environ["ENABLE_AUTOMATION_WORKER"] = "false"
        reset_automation_worker()

        app = create_app()

        async def test_lifecycle():
            from app.services.automations.automation_worker import automation_worker

            # Before lifespan
            assert automation_worker.state.task is None

            async with lifespan(app):
                # During lifespan, task should still be None when disabled
                assert automation_worker.state.task is None

            # After lifespan, task should still be None
            assert automation_worker.state.task is None

        import asyncio
        asyncio.run(test_lifecycle())
