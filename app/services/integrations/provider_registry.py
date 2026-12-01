from __future__ import annotations

from app.services.integrations.base_provider import BaseIntegrationProvider
from app.services.integrations.gmail_provider import GmailProvider
from app.services.integrations.google_calendar_provider import GoogleCalendarProvider
from app.services.integrations.google_classroom_provider import GoogleClassroomProvider
from app.services.integrations.google_drive_provider import GoogleDriveProvider
from app.services.integrations.google_tasks_provider import GoogleTasksProvider
from app.services.integrations.github_provider import GitHubProvider
from app.services.integrations.notion_provider import NotionProvider


class ProviderRegistry:
    """Registry of integration providers with catalog visibility control.

    Only providers with visible=True appear in normal user-facing integration
    lists and connection flows. Hidden providers remain available for existing
    dependencies and can be restored by setting visible=True.
    """

    def __init__(self) -> None:
        providers: list[BaseIntegrationProvider] = [
            GoogleCalendarProvider(),
            GmailProvider(),
            GoogleDriveProvider(),
            GoogleTasksProvider(),
            GoogleClassroomProvider(),
            NotionProvider(),
            GitHubProvider(),
        ]
        self.providers = {provider.id: provider for provider in providers}

    def list(self, visible_only: bool = True) -> list[BaseIntegrationProvider]:
        """List providers, optionally filtering to visible ones only.

        Args:
            visible_only: If True, return only providers with visible=True

        Returns:
            List of providers
        """
        providers = list(self.providers.values())
        if visible_only:
            providers = [p for p in providers if getattr(p, 'visible', True)]
        return providers

    def get(self, provider_id: str) -> BaseIntegrationProvider:
        provider = self.providers.get(provider_id)
        if not provider:
            raise ValueError(f"Unsupported integration provider: {provider_id}")
        return provider
