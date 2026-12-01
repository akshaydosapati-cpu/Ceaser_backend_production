from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
from typing import Any

from sqlalchemy.orm import Session

from app.models.integration import Integration
from app.services.audit_service import AuditService
from app.services.integrations.provider_registry import ProviderRegistry
from app.services.integrations.token_manager import TokenManager

logger = logging.getLogger(__name__)


@dataclass
class IntegrationToolResult:
    provider: str
    capability: str
    status: str
    data: dict[str, Any] = field(default_factory=dict)
    summary: str = ""
    source: str = "live_api"
    fetched_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    warnings: list[str] = field(default_factory=list)


class IntegrationExecutionEngine:
    def __init__(self, db: Session):
        self.db = db
        self.registry = ProviderRegistry()

    def execute(self, *, user_id: str, provider: str, capability: str, arguments: dict, request_id: str | None = None) -> IntegrationToolResult:
        provider_impl = self.registry.get(provider)
        integration = self.db.query(Integration).filter(Integration.user_id == user_id, Integration.provider == provider).first()
        if not integration or integration.status != "connected":
            return IntegrationToolResult(provider=provider, capability=capability, status="not_connected", summary=f"{provider_impl.name} is not connected.")
        if TokenManager().is_expired(integration):
            try:
                provider_impl.refresh_token(integration)
                self.db.commit()
                self.db.refresh(integration)
            except Exception as exc:
                logger.warning(
                    "Integration token refresh failed provider=%s capability=%s error=%s",
                    provider,
                    capability,
                    type(exc).__name__,
                )
                return IntegrationToolResult(
                    provider=provider,
                    capability=capability,
                    status="auth_failed",
                    summary=f"{provider_impl.name} needs to be reconnected before CEASER can read it.",
                    warnings=[type(exc).__name__],
                )

        # Dispatch must use the configured provider method for the capability.
        # Some capability IDs (e.g. "calendar.find_event") map to differently-named
        # provider methods (e.g. provider method "get_metadata").
        from app.services.integrations.integration_tool_service import CAPABILITY_DEFINITIONS

        cap_def = CAPABILITY_DEFINITIONS.get(capability)
        if not cap_def:
            return IntegrationToolResult(
                provider=provider,
                capability=capability,
                status="unsupported",
                summary=f"Unknown capability: {capability}",
            )

        expected_provider, configured_method, _, _ = cap_def
        if expected_provider != provider:
            return IntegrationToolResult(
                provider=provider,
                capability=capability,
                status="unsupported",
                summary=f"Capability {capability} is not configured for provider {provider}.",
            )

        method = getattr(provider_impl, configured_method, None)
        if not callable(method):
            return IntegrationToolResult(
                provider=provider,
                capability=capability,
                status="unsupported",
                summary=f"{provider_impl.name} does not support this action yet.",
            )

        try:
            import inspect

            sig = inspect.signature(method)
            has_var_keyword = any(
                param.kind == inspect.Parameter.VAR_KEYWORD
                for param in sig.parameters.values()
            )
            if not has_var_keyword:
                param_names = set(sig.parameters.keys())
                safe_arguments = {k: v for k, v in (arguments or {}).items() if k in param_names}
            else:
                safe_arguments = dict(arguments or {})
            safe_arguments.pop("integration", None)
            safe_arguments.pop("self", None)

            data = method(integration, **safe_arguments)
            result = IntegrationToolResult(
                provider=provider,
                capability=capability,
                status="completed",
                data=data if isinstance(data, dict) else {"result": data},
                summary=self._summary(capability, data if isinstance(data, dict) else {}),
            )
            AuditService(self.db).record(
                user_id=user_id,
                action="integration_capability_executed",
                resource_type="integration",
                resource_id=integration.id,
                metadata={"provider": provider, "capability": capability, "request_id": request_id},
                commit=False,
            )
            return result
        except Exception as exc:
            http_status = getattr(getattr(exc, "response", None), "status_code", None)
            logger.warning(
                "Integration capability failed provider=%s capability=%s method=%s error=%s http_status=%s",
                provider,
                capability,
                configured_method,
                type(exc).__name__,
                http_status,
            )
            warnings = [type(exc).__name__]
            if http_status is not None:
                warnings.append(f"http_status:{http_status}")
            return IntegrationToolResult(
                provider=provider,
                capability=capability,
                status="provider_error",
                summary=f"{provider_impl.name} could not be read right now. Please try again later or reconnect it from Integrations.",
                warnings=warnings,
            )

    def _summary(self, capability: str, data: dict[str, Any]) -> str:
        if capability == "github.list_repositories":
            return f"Found {len(data.get('repositories') or [])} visible repositories."
        if capability in {"github.resolve_repository", "github.summarize_repositories"}:
            return f"Found {len(data.get('repositories') or [])} matching repositories."
        if capability == "github.list_commits":
            return f"Found {len(data.get('commits') or [])} recent commits."
        if capability == "github.list_issues":
            return f"Found {len(data.get('issues') or [])} open issues."
        if capability == "github.list_pull_requests":
            return f"Found {len(data.get('pull_requests') or [])} open pull requests."
        if capability == "email.read_emails":
            return f"Found {len(data.get('messages') or data.get('items') or [])} Gmail messages."
        if capability == "email.get_message":
            status = data.get("content_status") or "unknown"
            return "Read Gmail message body." if status == "ok" else data.get("summary") or "Could not read Gmail message body."
        if capability == "drive.search_files":
            return f"Found {len(data.get('files') or data.get('items') or [])} Drive files."
        if capability == "drive.get_file_content":
            status = data.get("content_status") or "unknown"
            return "Read Drive file content." if status == "ok" else data.get("summary") or "Could not read Drive file content."
        if capability == "calendar.find_event":
            return f"Found {len(data.get('events') or data.get('items') or [])} calendar events."
        if capability == "notion.list_tasks":
            return f"Found {len(data.get('tasks') or [])} visible Notion tasks."
        if capability == "notion.list_members":
            return f"Found {len(data.get('members') or [])} visible Notion workspace members."
        if capability == "notion.create_task":
            task = data.get("task") or {}
            return f"Created Notion task: {task.get('title') or 'Untitled task'}."
        if capability == "notion.list_databases":
            return f"Found {len(data.get('databases') or [])} visible Notion databases."
        if capability == "notion.list_pages":
            return f"Found {len(data.get('pages') or [])} visible Notion pages."
        return "Integration action completed."
