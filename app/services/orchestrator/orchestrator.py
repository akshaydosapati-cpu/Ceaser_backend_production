from __future__ import annotations

import re
import asyncio
import logging
from dataclasses import asdict, replace
from time import perf_counter
from typing import Any
from datetime import date, datetime, timedelta
from uuid import uuid4

from sqlalchemy.orm import Session

from app.core.config.settings import settings
from app.schemas.task_state import TaskStateSchema
from app.services.state.state_merger import merge_state
from app.services.state.user_state_extractor import extract_user_state
from app.agents.v2 import AgentOrchestrator as SpecialistAgentOrchestrator, AgentRegistry
from app.engines.research_engine import ResearchEngine
from app.models.conversation import Conversation, Message
from app.models.project import Project, ProjectMember
from app.models.user import User
from app.repositories.file_repository import FileRepository
from app.services.conversation_service import ConversationService
from app.services.orchestrator.context_builder import ContextBuilder
from app.services.orchestrator.memory_capture import MemoryCapture
from app.services.orchestrator.memory_retriever import MemoryRetriever
from app.services.orchestrator.knowledge_router import KnowledgeRoute, KnowledgeRouter
from app.services.orchestrator.response_pipeline import ResponsePipeline
from app.services.orchestrator.response_planner import OperationType, response_planner
from app.services.orchestrator.suggestion_engine import SuggestionEngine
from app.services.project_service import ProjectService
from app.services.orchestrator.user_context_resolver import UserContextResolver
from app.services.execution_paths import FastChatRequest, FastChatService
from app.services.local_bolt_dispatcher import LocalBoltDispatcher
from app.services.image_generation import HuggingFaceImageGenerationProvider, ImageGenerationRequest, ImageGenerationService
from app.services.huggingface_dataset_service import HuggingFaceDatasetService
from app.services.github_project_service import GitHubProjectService
from app.services.device_gateway_service import DeviceGatewayService
from app.services.browser_automation_service import BrowserAutomationService
from app.services.social_publishing_service import SocialPublishingService
from app.models.social_publish import SocialPublishTask
from app.services.workflows.workflow_orchestrator import WorkflowOrchestrator
from app.services.integrations import IntegrationManager
from app.services.integrations.integration_execution_engine import IntegrationExecutionEngine, IntegrationToolResult
from app.services.integrations.integration_intent_resolver import IntegrationIntent, IntegrationIntentResolver
from app.services.integrations.integration_reference_store import build_result_set, latest_result_sets, resolve_reference
from app.services.integrations.integration_tool_service import CAPABILITY_DEFINITIONS
from app.intelligence.knowledge.context_builder import context_builder as intelligence_context_builder
from app.intelligence.knowledge.engine import KnowledgeEngine
from app.intelligence.knowledge.repository import KnowledgeRepository
from app.intelligence.orchestrator.intent_engine import intent_engine
from app.intelligence.orchestrator.models import IntentType
from app.intelligence.orchestrator.models import RequestContext
from app.intelligence.orchestrator.retrieval_planner import retrieval_planner
from app.core.database.session import database_timing


logger = logging.getLogger(__name__)


class CeaserOrchestrator:
    def __init__(self, db: Session):
        self.db = db
        self.user_context_resolver = UserContextResolver(db)
        self.memory_retriever = MemoryRetriever(db)
        self.knowledge_router = KnowledgeRouter()
        self.agent_registry = AgentRegistry()
        self.specialist_agents = SpecialistAgentOrchestrator()
        self.context_builder = ContextBuilder(db)
        self.memory_capture = MemoryCapture(db)
        self.conversations = ConversationService(db)
        self.research_engine = ResearchEngine()
        self.files = FileRepository(db)
        self.workflow_orchestrator = WorkflowOrchestrator(db)
        self.response_pipeline = ResponsePipeline()
        self.suggestion_engine = SuggestionEngine()
        self.fast_chat = FastChatService()
        self._direct_response_metadata: dict[str, Any] | None = None

    def handle_message(
        self,
        user_id: str,
        message: str,
        conversation_id: str | None = None,
        file_ids: list[str] | None = None,
        *,
        request_id: str | None = None,
        parent_message_id: str | None = None,
        device_id: str | None = None,
        desktop_file_context: dict | None = None,
        model_preference: str | None = None,
        force_live_web_search: bool = False,
        response_mode: str = "chat",
        aci_context: dict | None = None,
        image_model_preference: str | None = None,
    ) -> dict:
        attached_documents = self._attached_documents(user_id=user_id, file_ids=file_ids or [])
        if desktop_file_context:
            local_path = desktop_file_context.get("local_path") or desktop_file_context.get("path")
            filename = desktop_file_context.get("filename") or desktop_file_context.get("name") or (os.path.basename(local_path) if local_path else "Attached file")
            content = desktop_file_context.get("content") or ""
            if not content and local_path and os.path.exists(local_path):
                try:
                    ext = os.path.splitext(local_path)[1].lower()
                    if ext in {".txt", ".md", ".csv", ".json", ".js", ".ts", ".jsx", ".tsx", ".py", ".html", ".css", ".doc", ".docx"}:
                        with open(local_path, "r", encoding="utf-8", errors="ignore") as f:
                            content = f.read()[:12000]
                    elif ext == ".pdf":
                        try:
                            import pypdf
                            reader = pypdf.PdfReader(local_path)
                            pages_text = [page.extract_text() for page in reader.pages if page.extract_text()]
                            content = "\n".join(pages_text)[:12000]
                        except Exception:
                            with open(local_path, "rb") as f:
                                content = f.read(6000).decode("utf-8", errors="ignore")
                    else:
                        with open(local_path, "rb") as f:
                            content = f.read(6000).decode("utf-8", errors="ignore")
                except Exception as e:
                    content = f"Could not read local file content: {e}"
            logger.info(
                "ceaser_document_context_diagnostic has_desktop_file_context=True filename=%s content_chars=%s",
                filename,
                len(content),
            )
            attached_documents.append({
                "id": desktop_file_context.get("file_reference") or "desktop_file",
                "name": filename,
                "file_type": desktop_file_context.get("mime_type") or "application/octet-stream",
                "content": content,
            })
        if str(response_mode or "chat").lower() == "image" or self._is_image_generation_request(message):
            return self._generate_image_response(
                user_id=user_id,
                message=message,
                conversation_id=conversation_id,
                request_id=request_id,
                parent_message_id=parent_message_id,
                image_model_preference=image_model_preference,
            )

        effective_message = message
        if attached_documents:
            names = ", ".join(document["name"] for document in attached_documents)
            effective_message = f"{message}\n\nAttached document(s): {names}"

        conversation = self._get_conversation(conversation_id, user_id=user_id)
        conversation_context = self._conversation_context(conversation)
        follow_up_trace = self._follow_up_trace(
            message=message,
            conversation_context=conversation_context,
            parent_message_id=parent_message_id,
        )
        previous_artifacts = self._previous_artifacts(conversation_context)
        response_plan = response_planner.plan(
            message,
            conversation_context=conversation_context,
            previous_artifacts=previous_artifacts,
            follow_up_trace=follow_up_trace,
        )
        response_plan_payload = self._response_plan_payload(response_plan)
        effective_message = self._contextualize_follow_up(
            effective_message, follow_up_trace, response_plan=response_plan_payload
        )
        route_decision = self.knowledge_router.classify(
            message=message,
            has_attached_files=bool(attached_documents),
            is_follow_up=bool(follow_up_trace.get("follow_up_detected")),
        )
        if conversation:
            self.conversations.create_message(
                conversation_id=conversation.id,
                role="user",
                content=message,
                metadata={
                    "request_id": request_id,
                    "parent_message_id": parent_message_id,
                    "attached_files": [{"id": item["id"], "name": item["name"], "file_type": item["file_type"]} for item in attached_documents],
                    "follow_up_detected": follow_up_trace["follow_up_detected"],
                    "active_topic": follow_up_trace["active_topic"],
                    "active_subtopic": follow_up_trace.get("active_subtopic"),
                    "last_user_intent": follow_up_trace.get("follow_up_intent"),
                    "resolved_entities": follow_up_trace["resolved_entities"],
                    "context_source": follow_up_trace["context_source"],
                },
                ingest_knowledge=False,
            )
            if conversation.title == "New Chat":
                self.conversations.rename(conversation, self.conversations.generate_title(message))

        social_response = self._maybe_social_publish(user_id=user_id,message=message,device_id=device_id,media=desktop_file_context)
        if social_response:
            return self._direct_response(user_id=user_id,conversation=conversation,conversation_id=conversation_id,conversation_context=conversation_context,follow_up_trace=follow_up_trace,response=social_response["response"],selected_agents=social_response.get("agents",["Nova","Friday"]),workflow_type="social_publishing",summary=social_response["summary"],request_id=request_id,parent_message_id=parent_message_id,response_metadata={"social_publish":social_response.get("data")})

        github_write = self._maybe_github_write(
            user_id=user_id,
            message=message,
            conversation=conversation,
        )
        if github_write:
            return self._direct_response(
                user_id=user_id,
                conversation=conversation,
                conversation_id=conversation_id,
                conversation_context=conversation_context,
                follow_up_trace=follow_up_trace,
                response=github_write["response"],
                selected_agents=["Bolt"],
                workflow_type="github_write",
                summary=github_write["summary"],
                request_id=request_id,
                parent_message_id=parent_message_id,
                response_metadata={"pending_github_action": github_write.get("pending")},
            )

        # Integration routing must use the user's actual text, never the
        # contextual prompt wrapper added for a follow-up response.
        calendar_response = self._maybe_calendar_response(user_id=user_id, message=message) if route_decision.route is KnowledgeRoute.CALENDAR else None
        if calendar_response:
            return self._direct_response(
                user_id=user_id,
                conversation=conversation,
                conversation_id=conversation_id,
                conversation_context=conversation_context,
                follow_up_trace=follow_up_trace,
                response=calendar_response,
                selected_agents=["Alex"],
                workflow_type="calendar_lookup",
                summary="Calendar lookup completed.",
                request_id=request_id,
                parent_message_id=parent_message_id,
                response_metadata=self._consume_direct_response_metadata(),
            )

        integration_response = self._maybe_integration_response(user_id=user_id, message=message, conversation=conversation) if route_decision.route is KnowledgeRoute.INTEGRATION else None
        if integration_response:
            return self._direct_response(
                user_id=user_id,
                conversation=conversation,
                conversation_id=conversation_id,
                conversation_context=conversation_context,
                follow_up_trace=follow_up_trace,
                response=integration_response,
                selected_agents=["Alex"],
                workflow_type="integration_lookup",
                summary="Integration lookup completed.",
                request_id=request_id,
                parent_message_id=parent_message_id,
                response_metadata=self._consume_direct_response_metadata(),
            )

        project_members_response = self._maybe_project_members_response(user_id=user_id, message=message) if route_decision.route is KnowledgeRoute.MEMORY else None
        if project_members_response:
            return self._direct_response(
                user_id=user_id,
                conversation=conversation,
                conversation_id=conversation_id,
                conversation_context=conversation_context,
                follow_up_trace=follow_up_trace,
                response=project_members_response,
                selected_agents=["Bolt"],
                workflow_type="project_members_lookup",
                summary="Project members lookup completed.",
                request_id=request_id,
                parent_message_id=parent_message_id,
            )

        identity_memory_response = self._maybe_identity_memory_response(user_id=user_id, message=message) if route_decision.route is KnowledgeRoute.MEMORY else None
        if identity_memory_response:
            return self._direct_response(
                user_id=user_id,
                conversation=conversation,
                conversation_id=conversation_id,
                conversation_context=conversation_context,
                follow_up_trace=follow_up_trace,
                response=identity_memory_response,
                selected_agents=["Alex"],
                workflow_type="memory_identity",
                summary="Identity memory updated.",
                request_id=request_id,
                parent_message_id=parent_message_id,
            )

        browser_dispatch = self._maybe_dispatch_browser(user_id=user_id, message=message, request_id=request_id)
        if browser_dispatch:
            status = browser_dispatch.get("status")
            response = "I started that browser task on your connected Desktop Companion." if status == "queued" else "Connect an eligible Desktop Companion to continue the browser task." if status == "waiting_for_device" else f"The browser task could not start: {browser_dispatch.get('error') or 'unknown'}."
            return self._direct_response(user_id=user_id,conversation=conversation,conversation_id=conversation_id,conversation_context=conversation_context,follow_up_trace=follow_up_trace,response=response,selected_agents=["Friday"],workflow_type="browser_automation",summary="Browser task queued." if status=="queued" else "Browser task not started.",request_id=request_id,parent_message_id=parent_message_id)

        bolt_dispatch = self._maybe_dispatch_local_bolt(user_id=user_id, message=message, request_id=request_id)
        if bolt_dispatch:
            status = bolt_dispatch.get("status")
            response = (
                f"Bolt started the local project on your connected Desktop Companion. Project: {bolt_dispatch.get('project_name')}."
                if status == "queued" else
                "Bolt is ready, but an eligible Desktop Companion must be connected before local development can start."
            )
            return self._direct_response(
                user_id=user_id, conversation=conversation, conversation_id=conversation_id,
                conversation_context=conversation_context, follow_up_trace=follow_up_trace, response=response,
                selected_agents=["Bolt"], workflow_type="local_software_engineering",
                summary="Local Bolt task queued." if status == "queued" else "Waiting for an eligible Desktop Companion.",
                request_id=request_id, parent_message_id=parent_message_id,
            )

        workflow = None
        selected_agent_names = self._default_stream_agents(message)
        if self._non_generative_operation(response_plan_payload):
            selected_agent_names = [name for name in selected_agent_names if str(name).lower() != "bolt"]
        report_request = self._is_report_request(message)
        memory_first_context: dict[str, Any] | None = None
        memory_first_results: list[dict] = []
        if route_decision.route in {KnowledgeRoute.GENERAL, KnowledgeRoute.RESEARCH}:
            memory_first_context = self._knowledge_context(
                user_id=user_id,
                message=effective_message,
                conversation_id=conversation.id if conversation else conversation_id,
                file_ids=file_ids or [],
            )
            memory_first_results = self.memory_retriever.retrieve_relevant_memories(user_id=user_id, query=effective_message)
        has_internal_context = self._has_relevant_internal_context(
            message=effective_message,
            knowledge_context=memory_first_context,
            memories=memory_first_results,
        )
        research_result = self._execute_research(
            user_id=user_id,
            message=message,
            conversation_id=conversation.id if conversation else conversation_id,
            conversation_context=conversation_context,
            query=self._research_query(message, conversation_context),
            selected_agent_names=selected_agent_names,
            should_run_research=self._should_run_live_research(route=route_decision.route, has_internal_context=has_internal_context),
        )
        lightweight_follow_up = route_decision.route is KnowledgeRoute.FOLLOW_UP
        lightweight_normal = route_decision.route in {KnowledgeRoute.GENERAL, KnowledgeRoute.DESKTOP} and not self._requires_rich_context(message) and memory_first_context is None
        knowledge_context = memory_first_context or (self._lightweight_follow_up_context(follow_up_trace) if lightweight_follow_up else self._minimal_chat_context() if lightweight_normal else self._knowledge_context(
            user_id=user_id,
            message=effective_message,
            conversation_id=conversation.id if conversation else conversation_id,
            file_ids=file_ids or [],
        ))
        dataset_result = None
        if settings.huggingface_datasets_enabled and not is_coding_request:
            dataset_result = HuggingFaceDatasetService().search(effective_message)
            if dataset_result["evidence"]:
                existing = str(knowledge_context.get("evidence") or "")
                knowledge_context["evidence"] = "\n\n".join(part for part in (existing, dataset_result["evidence"]) if part)
                knowledge_context["retrieval_sources"] = list(dict.fromkeys([*(knowledge_context.get("retrieval_sources") or []), "huggingface_dataset"]))
        memories = memory_first_results if memory_first_context is not None else [] if lightweight_follow_up or lightweight_normal else self.memory_retriever.retrieve_relevant_memories(user_id=user_id, query=message)
        specialist_plan = self.specialist_agents.prepare(
            message,
            {
                "conversation": conversation_context.get("messages", [])[-8:],
                "memories": memories,
                "active_project": (knowledge_context.get("projects") or [None])[0] if isinstance(knowledge_context, dict) else None,
                "cloud_resources": knowledge_context.get("resources", []) if isinstance(knowledge_context, dict) else [],
                "available_capabilities": [item for definition in self.specialist_agents.registry.enabled() for item in definition.allowed_capability_categories],
            },
        ) if settings.agents_enabled else None
        captured_memories = self.memory_capture.capture(user_id=user_id, message=message)
        # Build integration tools context for LLM tool calling
        integration_tools_context = self._build_integration_tools_context(user_id)

        user_obj = self.db.query(User).filter(User.id == user_id).first()
        user_profile = {
            "id": user_id,
            "email": user_obj.email if user_obj else None,
            "display_name": (user_obj.profile.display_name if user_obj and hasattr(user_obj, 'profile') and user_obj.profile else None) or (user_obj.email.split('@')[0] if user_obj and user_obj.email else "User"),
            "is_founder": user_obj and user_obj.email and ("akshay" in user_obj.email.lower() or "dosapati" in user_obj.email.lower()),
        }

        final_response = self.response_pipeline.generate(
            message=message,
            context={
                "scope": {"name": "CEASER", "type": "personal_ai_os"},
                "current_message": message,
                "latest_user_message": message,
                "resolved_request_context": effective_message,
                "memories": memories,
                "conversation": self._follow_up_generation_context(conversation_context, follow_up_trace) if lightweight_follow_up else conversation_context["messages"],
                "conversation_summary": conversation_context.get("summary"),
                "previous_research": conversation_context["previous_research"],
                "projects": [],
                "documents": attached_documents,
                "knowledge_context": knowledge_context,
                "follow_up_trace": follow_up_trace,
                "merged_contributions": {
                    "selected_agents": selected_agent_names,
                    "contributions": workflow.contributions if workflow else [],
                    "summary": workflow.result_summary if workflow else "",
                    "workflow_response": workflow.final_response if workflow else "",
                    "specialist_plan": specialist_plan,
                },
                "report_request": report_request,
                "research_result": research_result.model_dump() if research_result else None,
                "model_preference": model_preference,
                "force_live_web_search": force_live_web_search,
                "user_id": user_id,
                "db": self.db,
                "user_profile": user_profile,
                **integration_tools_context,
            },
        )
        captured_response_memories = self.memory_capture.capture_interaction(
            user_id=user_id,
            user_message=message,
            assistant_response=final_response,
        )
        suggestions = self._generate_suggestions(
            user_query=message,
            response_text=final_response,
            conversation=conversation,
            conversation_context=conversation_context,
            intent=knowledge_context.get("intent"),
            retrieval_scope=knowledge_context.get("retrieval_scope"),
            output_format=knowledge_context.get("output_format"),
            intent_domain=knowledge_context.get("intent_domain"),
            intent_subdomain=knowledge_context.get("intent_subdomain"),
            request_id=request_id,
            parent_message_id=parent_message_id,
            active_topic=follow_up_trace.get("active_topic"),
        )
        response_payload = {
            "scope": "personal_ai_os",
            "conversation_id": conversation.id if conversation else conversation_id,
            "selected_agents": selected_agent_names,
            "contributions": workflow.contributions if workflow else [],
            "contribution_summary": workflow.result_summary if workflow else "Response generated.",
            "memories_used": memories,
            "research": research_result.model_dump() if research_result else None,
            "workflow": {
                "id": workflow.workflow_id,
                "type": workflow.workflow_type,
                "status": workflow.status,
                "steps": workflow.steps,
                "summary": workflow.result_summary,
            } if workflow else None,
            "context_summary": {
                "user_id": user_id,
                "scope_name": "CEASER",
                "memory_count": len(memories),
                "project_count": 0,
                "conversation_message_count": len(conversation_context["messages"]),
                "enabled_agent_count": len(selected_agent_names),
                "captured_memory_count": len(captured_memories) + len(captured_response_memories),
                "attached_document_count": len(attached_documents),
                "workflow_id": workflow.workflow_id if workflow else None,
                "request_id": request_id,
                "parent_message_id": parent_message_id,
                "history_message_count": conversation_context.get("history_message_count", 0),
                "history_token_count": conversation_context.get("history_token_count", 0),
                "follow_up_detected": follow_up_trace.get("follow_up_detected", False),
                "active_topic": follow_up_trace.get("active_topic"),
                "resolved_entities": follow_up_trace.get("resolved_entities", []),
                "context_source": follow_up_trace.get("context_source", []),
            },
            "suggestions": [asdict(item) for item in suggestions],
            "response": final_response,
        }
        if conversation:
            assistant_message = self.conversations.create_message(
                conversation_id=conversation.id,
                role="assistant",
                content=final_response,
                metadata={key: value for key, value in response_payload.items() if key not in {"conversation_id", "response"}},
                ingest_knowledge=False,
            )
            bound = self._bind_suggestions(
                suggestions=suggestions,
                conversation_id=conversation.id,
                parent_message_id=assistant_message.id,
                active_topic=follow_up_trace.get("active_topic"),
            )
            response_payload["suggestions"] = [asdict(item) for item in bound]
            assistant_message.extra_metadata = {
                **(assistant_message.extra_metadata or {}),
                **{key: value for key, value in response_payload.items() if key not in {"conversation_id", "response"}},
            }
            self.db.add(assistant_message)
            self.db.commit()
            self.db.refresh(assistant_message)
            self._persist_conversation_state(
                conversation=conversation,
                message=message,
                response=final_response,
                follow_up_trace=follow_up_trace,
                previous_state=conversation_context.get("persisted_state") or {},
            )
        return response_payload

    async def prepare_stream_request(
        self,
        user_id: str,
        message: str,
        conversation_id: str | None = None,
        file_ids: list[str] | None = None,
        *,
        request_id: str | None = None,
        parent_message_id: str | None = None,
        model_preference: str | None = None,
        force_live_web_search: bool = False,
        aci_context: dict | None = None,
        conversation: Conversation | None = None,
        desktop_file_context: dict | None = None,
    ) -> dict[str, Any]:
        started = perf_counter()
        request_trace: dict[str, Any] = {}
        stage_started = perf_counter()
        stage_db_count, stage_db_ms = database_timing()

        def mark_stage(stage: str) -> None:
            nonlocal stage_started, stage_db_count, stage_db_ms
            duration_ms = round((perf_counter() - stage_started) * 1000, 2)
            db_count, db_ms = database_timing()
            query_count = max(0, db_count - stage_db_count)
            query_ms = round(max(0.0, db_ms - stage_db_ms), 2)
            request_trace.setdefault("stage_timings", []).append({
                "stage": stage,
                "duration_ms": duration_ms,
                "db_queries": query_count,
                "db_ms": query_ms,
            })
            log_started = perf_counter()
            logger.info(
                "ceaser_prepare_stage request_id=%s stage=%s duration_ms=%s db_queries=%s db_ms=%s",
                request_id, stage, duration_ms, query_count, query_ms,
            )
            request_trace["logging_ms"] = request_trace.get("logging_ms", 0.0) + (perf_counter() - log_started) * 1000
            stage_started = perf_counter()
            stage_db_count, stage_db_ms = db_count, db_ms

        logger.info("ceaser_prepare_stage request_id=%s stage=preparation_started duration_ms=0", request_id)
        attached_documents = self._attached_documents(user_id=user_id, file_ids=file_ids or [], trace=request_trace)
        if desktop_file_context:
            local_path = desktop_file_context.get("local_path") or desktop_file_context.get("path")
            filename = desktop_file_context.get("filename") or desktop_file_context.get("name") or (os.path.basename(local_path) if local_path else "Attached file")
            content = desktop_file_context.get("content") or ""
            if not content and local_path and os.path.exists(local_path):
                try:
                    ext = os.path.splitext(local_path)[1].lower()
                    if ext in {".txt", ".md", ".csv", ".json", ".js", ".ts", ".jsx", ".tsx", ".py", ".html", ".css", ".doc", ".docx"}:
                        with open(local_path, "r", encoding="utf-8", errors="ignore") as f:
                            content = f.read()[:12000]
                    elif ext == ".pdf":
                        try:
                            import pypdf
                            reader = pypdf.PdfReader(local_path)
                            pages_text = [page.extract_text() for page in reader.pages if page.extract_text()]
                            content = "\n".join(pages_text)[:12000]
                        except Exception:
                            with open(local_path, "rb") as f:
                                content = f.read(6000).decode("utf-8", errors="ignore")
                    else:
                        with open(local_path, "rb") as f:
                            content = f.read(6000).decode("utf-8", errors="ignore")
                except Exception as e:
                    content = f"Could not read local file content: {e}"
            logger.info(
                "ceaser_document_context_diagnostic has_desktop_file_context=True filename=%s content_chars=%s",
                filename,
                len(content),
            )
            attached_documents.append({
                "id": desktop_file_context.get("file_reference") or "desktop_file",
                "name": filename,
                "file_type": desktop_file_context.get("mime_type") or "application/octet-stream",
                "content": content,
            })
        mark_stage("attached_documents")
        effective_message = message
        if attached_documents:
            names = ", ".join(document["name"] for document in attached_documents)
            effective_message = f"{message}\n\nAttached document(s): {names}"
        is_file_summary_request = self._looks_like_file_summary_request(effective_message, attached_documents)
        if is_file_summary_request:
            attached_documents = self._attached_documents(
                user_id=user_id,
                file_ids=file_ids or [],
                include_content=False,
                trace=request_trace,
            )

        conversation = conversation or self._get_conversation(conversation_id, user_id=user_id)
        if conversation is not None and conversation.user_id != user_id:
            raise ValueError("Conversation not found.")
        mark_stage("conversation_lookup")
        conversation_context = self._conversation_context(conversation)
        mark_stage("history_load")
        follow_up_trace = self._follow_up_trace(
            message=message,
            conversation_context=conversation_context,
            parent_message_id=parent_message_id,
        )
        previous_artifacts = self._previous_artifacts(conversation_context)
        response_plan = response_planner.plan(
            message,
            conversation_context=conversation_context,
            previous_artifacts=previous_artifacts,
            follow_up_trace=follow_up_trace,
        )
        response_plan_payload = self._response_plan_payload(response_plan)
        effective_message = self._contextualize_follow_up(
            effective_message, follow_up_trace, response_plan=response_plan_payload
        )
        route_decision = self.knowledge_router.classify(
            message=message,
            has_attached_files=bool(attached_documents),
            is_follow_up=bool(follow_up_trace.get("follow_up_detected")),
        )
        mark_stage("knowledge_classification")

        user_message_metadata = {
            "request_id": request_id,
            "parent_message_id": parent_message_id,
            "attached_files": [{"id": item["id"], "name": item["name"], "file_type": item["file_type"]} for item in attached_documents],
            "follow_up_detected": follow_up_trace["follow_up_detected"],
            "active_topic": follow_up_trace["active_topic"],
            "active_subtopic": follow_up_trace.get("active_subtopic"),
            "last_user_intent": follow_up_trace.get("follow_up_intent"),
            "resolved_entities": follow_up_trace["resolved_entities"],
            "context_source": follow_up_trace["context_source"],
        }

        # Direct provider responses persist the turn after the first token is
        # forwarded. Direct local/integration results still persist here.
        defer_user_turn = route_decision.route not in {
            KnowledgeRoute.CALENDAR,
            KnowledgeRoute.INTEGRATION,
            KnowledgeRoute.MEMORY,
        }
        if conversation and not defer_user_turn:
            self.conversations.create_message(
                conversation_id=conversation.id,
                role="user",
                content=message,
                metadata=user_message_metadata,
                ingest_knowledge=False,
            )
            if conversation.title == "New Chat":
                self.conversations.rename(conversation, self.conversations.generate_title(message))

        calendar_response = self._maybe_calendar_response(user_id=user_id, message=message) if route_decision.route is KnowledgeRoute.CALENDAR else None
        if calendar_response:
            return {
                "mode": "direct",
                "user_id": user_id,
                "conversation": conversation,
                "conversation_id": conversation.id if conversation else conversation_id,
                "conversation_context": conversation_context,
                "follow_up_trace": follow_up_trace,
                "response": calendar_response,
                "selected_agents": ["Alex"],
                "workflow_type": "calendar_lookup",
                "summary": "Calendar lookup completed.",
                "request_id": request_id,
                "parent_message_id": parent_message_id,
            }

        integration_response = self._maybe_integration_response(user_id=user_id, message=message, conversation=conversation) if route_decision.route is KnowledgeRoute.INTEGRATION else None
        if integration_response:
            return {
                "mode": "direct",
                "user_id": user_id,
                "conversation": conversation,
                "conversation_id": conversation.id if conversation else conversation_id,
                "conversation_context": conversation_context,
                "follow_up_trace": follow_up_trace,
                "response": integration_response,
                "selected_agents": ["Alex"],
                "workflow_type": "integration_lookup",
                "summary": "Integration lookup completed.",
                "request_id": request_id,
                "parent_message_id": parent_message_id,
                "response_metadata": self._consume_direct_response_metadata(),
            }

        project_members_response = self._maybe_project_members_response(user_id=user_id, message=message) if route_decision.route is KnowledgeRoute.MEMORY else None
        if project_members_response:
            return {
                "mode": "direct",
                "user_id": user_id,
                "conversation": conversation,
                "conversation_id": conversation.id if conversation else conversation_id,
                "conversation_context": conversation_context,
                "follow_up_trace": follow_up_trace,
                "response": project_members_response,
                "selected_agents": ["Bolt"],
                "workflow_type": "project_members_lookup",
                "summary": "Project members lookup completed.",
                "request_id": request_id,
                "parent_message_id": parent_message_id,
            }

        identity_memory_response = self._maybe_identity_memory_response(user_id=user_id, message=message) if route_decision.route is KnowledgeRoute.MEMORY else None
        if identity_memory_response:
            return {
                "mode": "direct",
                "user_id": user_id,
                "conversation": conversation,
                "conversation_id": conversation.id if conversation else conversation_id,
                "conversation_context": conversation_context,
                "follow_up_trace": follow_up_trace,
                "response": identity_memory_response,
                "selected_agents": ["Alex"],
                "workflow_type": "memory_identity",
                "summary": "Identity memory updated.",
                "request_id": request_id,
                "parent_message_id": parent_message_id,
            }

        selected_agent_names: list[str] = []
        report_request = self._is_report_request(message)
        workflow = None
        research_result = None
        memory_first_context: dict[str, Any] | None = None
        memory_first_results: list[dict] = []
        routing_started = perf_counter()
        explicit_workflow = self._is_explicit_workflow_creation_request(message)
        if explicit_workflow:
            request_mode = "AGENTIC_WORKFLOW"
        elif route_decision.route in {KnowledgeRoute.INTEGRATION, KnowledgeRoute.CALENDAR, KnowledgeRoute.DESKTOP}:
            request_mode = "PLUGIN_ACTION"
        elif route_decision.route is KnowledgeRoute.RESEARCH:
            request_mode = "FRESH_WEB_CHAT"
        elif route_decision.route in {KnowledgeRoute.MEMORY, KnowledgeRoute.FILE, KnowledgeRoute.FOLLOW_UP}:
            request_mode = "CONTEXTUAL_CHAT"
        else:
            request_mode = "DIRECT_CHAT"

        # _requires_rich_context fires on topic keywords (business, startup,
        # strategy). Without attached files there is nothing to retrieve from the
        # knowledge base, so forcing the full RAG pipeline is wasted work.
        # Only allow rich-context retrieval when the user actually attached files.
        rich_context_required = bool(
            (attached_documents or file_ids)
            and self._requires_rich_context(message)
        )
        simple_chat_request = self.fast_chat.accepts(FastChatRequest(
            route=route_decision,
            has_attachments=bool(attached_documents),
            has_file_ids=bool(file_ids),
            report_requested=report_request,
            rich_context_required=rich_context_required,
            live_web_requested=force_live_web_search,
        ))

        # Ordinary chat does not need specialist-agent resolution. Keep this
        # branch before agent selection so registry/workflow work cannot delay
        # the provider hot path.
        if explicit_workflow:
            workflow = await self.workflow_orchestrator.run(
                user_id=user_id,
                message=message,
                conversation_id=conversation_id,
                file_ids=file_ids or [],
            )
            selected_agent_names = workflow.selected_agents
            if route_decision.route is KnowledgeRoute.RESEARCH and self._should_run_research(message, selected_agent_names):
                research_result = self._maybe_research(query=self._research_query(message, conversation_context), selected_agent_names=selected_agent_names)
        elif request_mode != "DIRECT_CHAT":
            selected_agent_names = self._default_stream_agents(message)
        mark_stage("agent_or_workflow_selection")

        # Store workflow result in prepared so finalize_stream_response can access it
        workflow_result = workflow if explicit_workflow else None

        routing_finished = perf_counter()
        retrieval_started = perf_counter()

        # Deep user-scoped retrieval is reserved for requests that explicitly
        # need files or remembered personal context. Stable explanations and
        # writing/coding questions take the direct provider path.
        if not simple_chat_request and (
            route_decision.route in {KnowledgeRoute.MEMORY, KnowledgeRoute.FILE, KnowledgeRoute.RESEARCH}
            or report_request
            or self._requires_rich_context(message)
        ):
            memory_first_context = self._knowledge_context(
                user_id=user_id,
                message=effective_message,
                conversation_id=conversation.id if conversation else conversation_id,
                file_ids=file_ids or [],
            )
        mark_stage("context_mode_and_rag_decision")
        if route_decision.route is KnowledgeRoute.MEMORY:
            memory_first_results = self.memory_retriever.retrieve_relevant_memories(user_id=user_id, query=effective_message, limit=8)
        mark_stage("memory_decision")
        has_internal_context = self._has_relevant_internal_context(
            message=effective_message,
            knowledge_context=memory_first_context,
            memories=memory_first_results,
        )
        tool_calls_started = perf_counter()
        is_coding_request = (
            not self._non_generative_operation(response_plan_payload)
            and (
                "Bolt" in selected_agent_names
                or bool(
                    re.search(
                        r"\b(?:code|coding|program|script|function|component|html|css|javascript|typescript|python|java|sql|debug)\b",
                        message,
                        re.I,
                    )
                )
            )
        )
        explicit_research_request = bool(re.search(r"\b(?:search|research|latest|current|documentation|docs|sources)\b", message, re.I))
        web_search_requested = (not is_coding_request or explicit_research_request) and (
            force_live_web_search
            or (
                not research_result
                and self._should_run_live_research(
                    route=route_decision.route,
                    has_internal_context=has_internal_context,
                )
            )
        )
        if web_search_requested:
            research_result = self._maybe_research(
                query=self._research_query(message, conversation_context),
                selected_agent_names=selected_agent_names,
            )
        tool_calls_finished = perf_counter()
        mark_stage("web_and_tool_decision")

        lightweight_follow_up = route_decision.route is KnowledgeRoute.FOLLOW_UP
        lightweight_normal = simple_chat_request or request_mode in {"DIRECT_CHAT", "FRESH_WEB_CHAT"}
        fast_context = self.fast_chat.build_context(
            route=route_decision,
            follow_up_trace=follow_up_trace,
            minimal_factory=self._minimal_chat_context,
            follow_up_factory=self._lightweight_follow_up_context,
            allow_minimal=lightweight_normal,
        ) if lightweight_normal or lightweight_follow_up else None
        knowledge_context = memory_first_context or fast_context or self._knowledge_context(
            user_id=user_id,
            message=effective_message,
            conversation_id=conversation.id if conversation else conversation_id,
            file_ids=file_ids or [],
        )
        dataset_started = perf_counter()
        dataset_result = None
        if settings.huggingface_datasets_enabled and self._should_use_dataset(message, route_decision.route):
            dataset_result = HuggingFaceDatasetService().search(effective_message)
            if dataset_result["evidence"]:
                existing = str(knowledge_context.get("evidence") or "")
                knowledge_context["evidence"] = "\n\n".join(part for part in (existing, dataset_result["evidence"]) if part)
                knowledge_context["retrieval_sources"] = list(dict.fromkeys([*(knowledge_context.get("retrieval_sources") or []), "huggingface_dataset"]))
        dataset_finished = perf_counter()
        mark_stage("dataset_decision")
        skip_memory_retrieval = route_decision.route is not KnowledgeRoute.MEMORY
        memories = memory_first_results if memory_first_context is not None else [] if skip_memory_retrieval else self.memory_retriever.retrieve_relevant_memories(user_id=user_id, query=effective_message)
        retrieval_finished = perf_counter()
        mark_stage("prompt_context_assembly")
        # Memory capture is post-response work. It must never delay provider
        # invocation or the first visible token.
        captured_memories: list[dict] = []
        integration_tools_context = self._build_integration_tools_context(user_id)
        research_timings = research_result.timings if research_result else {}
        observability = {
            "prepare_ms": round((perf_counter() - started) * 1000, 2),
            "stage_timings": list(request_trace.get("stage_timings", [])),
            "routing_ms": round((routing_finished - routing_started) * 1000, 2),
            "tool_calls_ms": round((tool_calls_finished - tool_calls_started) * 1000, 2),
            "retrieval_time_ms": round((retrieval_finished - retrieval_started) * 1000, 2),
            "intent_ms": knowledge_context.get("_intent_ms"),
            "context_tokens": knowledge_context.get("_context_tokens"),
            "retrieval_scope": knowledge_context.get("retrieval_scope"),
            "internal_context_found": has_internal_context,
            "memory_match_count": len(memory_first_results),
            "web_search_requested": web_search_requested,
            "context_mode": "follow_up" if lightweight_follow_up else "minimal" if lightweight_normal else "retrieval",
            "knowledge_route": route_decision.route.value,
            "knowledge_route_reason": route_decision.reason,
            "retrieval_sources": knowledge_context.get("retrieval_sources", []),
            "dataset_rows": len(dataset_result["rows"]) if dataset_result else 0,
            "dataset_ms": round((dataset_finished - dataset_started) * 1000, 2),
            "request_mode": request_mode,
            "memory_used": bool(memories),
            "rag_used": bool(memory_first_context),
            "web_used": bool(research_result),
            "search_ms": research_timings.get("search_ms", 0.0),
            "extraction_ms": research_timings.get("extraction_ms", 0.0),
            "research_assembly_ms": research_timings.get("research_assembly_ms", 0.0),
            "research_total_ms": research_timings.get("research_total_ms", 0.0),
            "dataset_used": bool(dataset_result and dataset_result.get("rows")),
            "file_lookup_ms": request_trace.get("file_lookup_ms") or knowledge_context.get("file_lookup_ms"),
            "permission_check_ms": request_trace.get("permission_check_ms"),
            "document_metadata_load_ms": knowledge_context.get("document_metadata_load_ms"),
            "chunk_load_ms": knowledge_context.get("chunk_load_ms"),
            "vector_search_ms": knowledge_context.get("vector_search_ms"),
            "keyword_search_ms": knowledge_context.get("keyword_search_ms"),
            "rerank_ms": knowledge_context.get("rerank_ms"),
            "context_build_ms": knowledge_context.get("context_build_ms"),
            "prompt_tokens": knowledge_context.get("prompt_tokens"),
            "selected_chunks": knowledge_context.get("selected_chunks"),
            "cache_hit": knowledge_context.get("cache_hit"),
            "recent_messages_count": len(conversation_context.get("messages") or []),
            "conversation_summary_used": bool(conversation_context.get("summary")),
            "active_topic_used": bool(follow_up_trace.get("active_topic")),
            "continuation_detected": bool(follow_up_trace.get("follow_up_detected")),
            "reference_resolution_source": follow_up_trace.get("context_source", []),
            "global_memory_used": bool(memories),
            "stage_timings": request_trace.get("stage_timings", []),
        }
        prepared = {
            "mode": "generate",
            "user_id": user_id,
            "message": message,
            "effective_message": effective_message,
            "conversation": conversation,
            "conversation_id": conversation.id if conversation else conversation_id,
            "conversation_context": conversation_context,
            "attached_documents": attached_documents,
            "selected_agents": selected_agent_names,
            "workflow": workflow,
            "research_result": research_result,
            "memories": memories,
            "knowledge_context": knowledge_context,
            "captured_memories": captured_memories,
            "observability": observability,
            "request_id": request_id,
            "parent_message_id": parent_message_id,
            "follow_up_trace": follow_up_trace,
            "defer_user_turn": defer_user_turn,
            "original_message": message,
            "user_message_metadata": user_message_metadata,
            "context": {
                "scope": {"name": "CEASER", "type": "personal_ai_os"},
                "aci_context": aci_context,
                "current_message": message,
                "latest_user_message": message,
                "resolved_request_context": effective_message,
                "memories": memories,
                "conversation": self._follow_up_generation_context(conversation_context, follow_up_trace) if lightweight_follow_up else conversation_context["messages"],
                "conversation_summary": conversation_context.get("summary"),
                "previous_research": conversation_context["previous_research"],
                "projects": [],
                "documents": attached_documents,
                "knowledge_context": knowledge_context,
                "follow_up_trace": follow_up_trace,
                "response_plan": response_plan_payload,
                "merged_contributions": {
                    "selected_agents": selected_agent_names,
                    "contributions": workflow.contributions if workflow else [],
                    "summary": workflow.result_summary if workflow else "",
                    "workflow_response": workflow.final_response if workflow else "",
                },
                "model_preference": model_preference,
                "force_live_web_search": force_live_web_search,
                "report_request": report_request,
                "research_result": research_result.model_dump() if research_result else None,
                "user_id": user_id,
                "db": self.db,
                **integration_tools_context,
            },
        }
        observability["prepare_ms"] = round((perf_counter() - started) * 1000, 2)
        observability["prepare_logging_ms"] = round(request_trace.get("logging_ms", 0.0), 2)
        observability["prepare_unattributed_ms"] = round(max(0.0, observability["prepare_ms"] - sum(
            stage["duration_ms"] for stage in request_trace.get("stage_timings", [])
        ) - observability["prepare_logging_ms"]), 2)
        prepared["workflow"] = workflow_result
        return prepared

    def begin_stream_response(self, prepared: dict[str, Any]) -> Message | None:
        """Create a durable assistant message before a long stream finishes."""
        conversation = prepared.get("conversation")
        if not conversation:
            return None
        assistant_metadata = {
                "streaming": True,
                "request_id": prepared.get("request_id"),
                "parent_message_id": prepared.get("parent_message_id"),
            }
        if prepared.get("defer_user_turn"):
            title = self.conversations.generate_title(prepared["original_message"]) if conversation.title == "New Chat" else None
            assistant = self.conversations.begin_stream_turn(
                conversation,
                user_content=prepared["original_message"],
                user_metadata=prepared.get("user_message_metadata"),
                assistant_metadata=assistant_metadata,
                title=title,
            )
        else:
            assistant = self.conversations.create_message(
                conversation_id=conversation.id, role="assistant", content="",
                metadata=assistant_metadata, ingest_knowledge=False,
            )
        # Retain the ID inside the worker before cancellation can discard its
        # return value. Message metadata is encrypted and cannot be SQL-filtered.
        prepared["assistant_message_id"] = assistant.id
        return assistant

    def persist_stream_response(self, assistant_message: Message | None, content: str) -> None:
        """Checkpoint partial text so a browser refresh never loses a stream."""
        if not assistant_message or not content:
            return
        assistant_message.content = content
        self.db.add(assistant_message)
        self.db.commit()
        self.db.refresh(assistant_message)

    def finalize_stream_response(self, prepared: dict[str, Any], final_response: str, assistant_message: Message | None = None) -> dict[str, Any]:
        if prepared["mode"] == "direct":
            return self._direct_response(
                user_id=prepared["user_id"],
                conversation=prepared["conversation"],
                conversation_id=prepared["conversation_id"],
                conversation_context=prepared["conversation_context"],
                follow_up_trace=prepared.get("follow_up_trace") or {},
                response=prepared["response"],
                selected_agents=prepared["selected_agents"],
                workflow_type=prepared["workflow_type"],
                summary=prepared["summary"],
                request_id=prepared.get("request_id"),
                parent_message_id=prepared.get("parent_message_id"),
                response_metadata=prepared.get("response_metadata"),
            )

        if self.response_pipeline.requires_structured_response(prepared.get("context", {})):
            final_response = self.response_pipeline.normalize_structured_response(
                final_response,
                project_report=bool(prepared.get("context", {}).get("report_request")),
            )

        workflow = prepared.get("workflow")
        follow_up_trace = prepared.get("follow_up_trace") or {}
        captured_response_memories = self.memory_capture.capture_interaction(
            user_id=prepared["user_id"],
            user_message=prepared["message"],
            assistant_response=final_response,
        )
        # Generate deterministic fallback suggestions inside DB worker to avoid
        # blocking network LLM call. The async layer will generate AI suggestions
        # after DB settlement completes.
        category = self.suggestion_engine._detect_category(
            user_query=prepared["message"],
            response_text=final_response,
            intent=prepared.get("knowledge_context", {}).get("intent"),
            retrieval_scope=prepared.get("observability", {}).get("retrieval_scope"),
            output_format=prepared.get("knowledge_context", {}).get("output_format"),
            intent_domain=prepared.get("knowledge_context", {}).get("intent_domain"),
            intent_subdomain=prepared.get("knowledge_context", {}).get("intent_subdomain"),
        )
        suggestions = self.suggestion_engine._intent_fallback(
            category=category,
            user_query=prepared["message"],
            response_text=final_response,
            recent_suggestions=self._recent_suggestions(prepared.get("conversation")),
            max_items=5,
        )
        response_payload = {
            "scope": "personal_ai_os",
            "conversation_id": prepared["conversation_id"],
            "selected_agents": prepared["selected_agents"],
            "contributions": workflow.contributions if workflow else [],
            "contribution_summary": workflow.result_summary if workflow else "Response generated.",
            "memories_used": prepared["memories"],
            "research": prepared["research_result"].model_dump() if prepared.get("research_result") else None,
            "workflow": {
                "id": workflow.workflow_id,
                "type": workflow.workflow_type,
                "status": workflow.status,
                "steps": workflow.steps,
                "summary": workflow.result_summary,
            } if workflow else None,
            "context_summary": {
                "user_id": prepared["user_id"],
                "scope_name": "CEASER",
                "memory_count": len(prepared["memories"]),
                "project_count": 0,
                "conversation_message_count": len(prepared["conversation_context"]["messages"]),
                "enabled_agent_count": len(prepared["selected_agents"]),
                "captured_memory_count": len(prepared["captured_memories"]) + len(captured_response_memories),
                "attached_document_count": len(prepared["attached_documents"]),
                "workflow_id": workflow.workflow_id if workflow else None,
                "provider": prepared.get("stream_trace", {}).get("provider"),
                "model": prepared.get("stream_trace", {}).get("model"),
                "fallback_used": prepared.get("stream_trace", {}).get("fallback_used"),
                "fallback_from": prepared.get("stream_trace", {}).get("fallback_from"),
                "request_id": prepared.get("request_id") or prepared.get("stream_trace", {}).get("request_id"),
                "parent_message_id": prepared.get("parent_message_id"),
                "upstream_ttft_ms": prepared.get("stream_trace", {}).get("first_token_ms"),
                "endpoint_ttft_ms": prepared.get("stream_trace", {}).get("endpoint_ttft_ms"),
                "total_time_ms": prepared.get("stream_trace", {}).get("total_time_ms"),
                "context_tokens": prepared.get("stream_trace", {}).get("context_tokens") or prepared.get("observability", {}).get("context_tokens"),
                "output_tokens": prepared.get("stream_trace", {}).get("output_tokens"),
                "retrieval_time_ms": prepared.get("stream_trace", {}).get("retrieval_time_ms") or prepared.get("observability", {}).get("retrieval_time_ms"),
                "provider_connect_ms": prepared.get("stream_trace", {}).get("provider_connect_ms"),
                "provider_generation_ms": prepared.get("stream_trace", {}).get("provider_generation_ms"),
                "retrieval_scope": prepared.get("observability", {}).get("retrieval_scope"),
                "retrieval_sources": prepared.get("observability", {}).get("retrieval_sources", []),
                "file_lookup_ms": prepared.get("observability", {}).get("file_lookup_ms"),
                "permission_check_ms": prepared.get("observability", {}).get("permission_check_ms"),
                "document_metadata_load_ms": prepared.get("observability", {}).get("document_metadata_load_ms"),
                "chunk_load_ms": prepared.get("observability", {}).get("chunk_load_ms"),
                "vector_search_ms": prepared.get("observability", {}).get("vector_search_ms"),
                "keyword_search_ms": prepared.get("observability", {}).get("keyword_search_ms"),
                "rerank_ms": prepared.get("observability", {}).get("rerank_ms"),
                "context_build_ms": prepared.get("observability", {}).get("context_build_ms"),
                "prompt_tokens": prepared.get("stream_trace", {}).get("prompt_tokens") or prepared.get("observability", {}).get("prompt_tokens"),
                "selected_chunks": prepared.get("observability", {}).get("selected_chunks"),
                "cache_hit": prepared.get("observability", {}).get("cache_hit"),
                "history_message_count": prepared.get("conversation_context", {}).get("history_message_count", 0),
                "history_token_count": prepared.get("conversation_context", {}).get("history_token_count", 0),
                "follow_up_detected": follow_up_trace.get("follow_up_detected", False),
                "active_topic": follow_up_trace.get("active_topic"),
                "resolved_entities": follow_up_trace.get("resolved_entities", []),
                "context_source": follow_up_trace.get("context_source", []),
            },
            "suggestions": [asdict(item) for item in suggestions],
            "response": final_response,
        }
        conversation = prepared.get("conversation")
        if conversation:
            if assistant_message is None:
                assistant_message = self.conversations.create_message(
                    conversation_id=conversation.id,
                    role="assistant",
                    content=final_response,
                    metadata={key: value for key, value in response_payload.items() if key not in {"conversation_id", "response"}},
                    ingest_knowledge=False,
                )
            else:
                assistant_message.content = final_response
            bound = self._bind_suggestions(
                suggestions=suggestions,
                conversation_id=conversation.id,
                parent_message_id=assistant_message.id,
                active_topic=follow_up_trace.get("active_topic"),
            )
            response_payload["suggestions"] = [asdict(item) for item in bound]
            assistant_message.extra_metadata = {
                **(assistant_message.extra_metadata or {}),
                "streaming": False,
                **{key: value for key, value in response_payload.items() if key not in {"conversation_id", "response"}},
            }
            self.db.add(assistant_message)
            self.db.commit()
            self.db.refresh(assistant_message)
            self._persist_conversation_state(
                conversation=conversation,
                message=prepared["message"],
                response=final_response,
                follow_up_trace=follow_up_trace,
                previous_state=prepared.get("conversation_context", {}).get("persisted_state") or {},
            )
        return response_payload

    def _knowledge_context(self, *, user_id: str, message: str, conversation_id: str | None, file_ids: list[str] | None = None) -> dict:
        async def build() -> dict:
            started = perf_counter()
            repository = KnowledgeRepository(self.db)
            document_metadata_started = perf_counter()
            source = repository.find_source_by_file_id(user_id=user_id, file_id=file_ids[0]) if file_ids else None
            request = RequestContext(
                user_id=user_id,
                message=message,
                conversation_id=conversation_id,
                interaction_mode="chat",
                source_id=source.id if source else None,
                selected_file_ids=file_ids or [],
                metadata={"rag_trace": {}},
            )
            intent_started = perf_counter()
            intent = await intent_engine.classify(request)
            intent_finished = perf_counter()
            plan = await retrieval_planner.build(request=request, intent=intent)
            retrieval_started = perf_counter()
            items = await KnowledgeEngine(self.db).retrieve(request=request, plan=plan)
            retrieval_finished = perf_counter()
            context_started = perf_counter()
            token_budget = 1800 if intent == IntentType.FILE_SUMMARY else 6000
            package = intelligence_context_builder.build(request=request, items=items, token_budget=token_budget)
            rag_trace = request.metadata.get("rag_trace", {})
            return {
                "intent": intent.value,
                "output_format": plan.output_format,
                "evidence": package.evidence_text,
                "source_count": len(package.items),
                "retrieval_scope": plan.retrieval_scope,
                "retrieval_sources": plan.retrieval_sources,
                "intent_domain": request.metadata.get("intent_domain"),
                "intent_subdomain": request.metadata.get("intent_subdomain"),
                "_intent_ms": round((intent_finished - intent_started) * 1000, 2),
                "_retrieval_ms": round((retrieval_finished - retrieval_started) * 1000, 2),
                "_context_total_ms": round((perf_counter() - started) * 1000, 2),
                "_context_tokens": max(1, round(len(package.evidence_text or "") / 4)),
                "document_metadata_load_ms": round((perf_counter() - document_metadata_started) * 1000, 2),
                "file_lookup_ms": rag_trace.get("file_lookup_ms"),
                "chunk_load_ms": rag_trace.get("chunk_load_ms"),
                "vector_search_ms": rag_trace.get("vector_search_ms"),
                "keyword_search_ms": rag_trace.get("keyword_search_ms"),
                "rerank_ms": rag_trace.get("rerank_ms"),
                "context_build_ms": round((perf_counter() - context_started) * 1000, 2),
                "prompt_tokens": max(1, round(len(package.evidence_text or "") / 4)),
                "selected_chunks": rag_trace.get("selected_chunks", len(package.items)),
                "cache_hit": rag_trace.get("cache_hit", False),
            }

        try:
            return self._run_async_blocking(build())
        except Exception:
            return {
                "intent": "unavailable",
                "output_format": "chat",
                "evidence": "",
                "source_count": 0,
                "retrieval_scope": "mixed",
                "retrieval_sources": [],
            }

    def _run_async_blocking(self, coro):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        coro.close()
        raise RuntimeError("Knowledge retrieval must run outside the active event loop.")

    def _direct_response(
        self,
        user_id: str,
        conversation: Conversation | None,
        conversation_id: str | None,
        conversation_context: dict,
        follow_up_trace: dict,
        response: str,
        selected_agents: list[str],
        workflow_type: str,
        summary: str,
        request_id: str | None = None,
        parent_message_id: str | None = None,
        response_metadata: dict | None = None,
    ) -> dict:
        suggestions = self._generate_suggestions(
            user_query=conversation_context.get("messages", [{}])[-1].get("content", "") if conversation_context.get("messages") else response,
            response_text=response,
            conversation=conversation,
            conversation_context=conversation_context,
            intent=workflow_type,
            retrieval_scope="direct",
            output_format="chat",
            intent_domain=None,
            intent_subdomain=None,
            request_id=request_id,
            parent_message_id=parent_message_id,
            active_topic=follow_up_trace.get("active_topic"),
        )
        response_payload = {
            "scope": "personal_ai_os",
            "conversation_id": conversation.id if conversation else conversation_id,
            "selected_agents": selected_agents,
            "contributions": [],
            "contribution_summary": summary,
            "memories_used": [],
            "research": None,
            "workflow": None,
            "context_summary": {
                "user_id": user_id,
                "scope_name": "CEASER",
                "memory_count": 0,
                "project_count": 0,
                "conversation_message_count": len(conversation_context["messages"]),
                "enabled_agent_count": len(selected_agents),
                "captured_memory_count": 0,
                "attached_document_count": 0,
                "workflow_id": None,
                "direct_response_type": workflow_type,
                "request_id": request_id,
                "parent_message_id": parent_message_id,
                "history_message_count": conversation_context.get("history_message_count", 0),
                "history_token_count": conversation_context.get("history_token_count", 0),
                "follow_up_detected": follow_up_trace.get("follow_up_detected", False),
                "active_topic": follow_up_trace.get("active_topic"),
                "resolved_entities": follow_up_trace.get("resolved_entities", []),
                "context_source": follow_up_trace.get("context_source", []),
            },
            "suggestions": [asdict(item) for item in suggestions],
            "response": response,
            **(response_metadata or {}),
        }
        if conversation:
            assistant_message = self.conversations.create_message(
                conversation_id=conversation.id,
                role="assistant",
                content=response,
                metadata={key: value for key, value in response_payload.items() if key not in {"conversation_id", "response"}},
                ingest_knowledge=False,
            )
            bound = self._bind_suggestions(
                suggestions=suggestions,
                conversation_id=conversation.id,
                parent_message_id=assistant_message.id,
                active_topic=follow_up_trace.get("active_topic"),
            )
            response_payload["suggestions"] = [asdict(item) for item in bound]
            assistant_message.extra_metadata = {
                **(assistant_message.extra_metadata or {}),
                **{key: value for key, value in response_payload.items() if key not in {"conversation_id", "response"}},
            }
            self.db.add(assistant_message)
            self.db.commit()
            self.db.refresh(assistant_message)
        return response_payload

    def _generate_suggestions(
        self,
        *,
        user_query: str,
        response_text: str,
        conversation: Conversation | None,
        conversation_context: dict | None,
        intent: str | None,
        retrieval_scope: str | None,
        output_format: str | None,
        intent_domain: str | None = None,
        intent_subdomain: str | None = None,
        request_id: str | None = None,
        parent_message_id: str | None = None,
        active_topic: str | None = None,
    ) -> list:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            generated = self.suggestion_engine.generate(
                user_query=user_query,
                response_text=response_text,
                intent=intent,
                retrieval_scope=retrieval_scope,
                output_format=output_format,
                intent_domain=intent_domain,
                intent_subdomain=intent_subdomain,
                conversation_context=conversation_context,
                recent_suggestions=self._recent_suggestions(conversation),
            )
        else:
            # Streaming finalization runs inside the event loop. The legacy
            # sync suggestion LLM would create an unawaited coroutine there;
            # use the deterministic, zero-network fallback on this path.
            category = self.suggestion_engine._detect_category(
                user_query=user_query,
                response_text=response_text,
                intent=intent,
                retrieval_scope=retrieval_scope,
                output_format=output_format,
                intent_domain=intent_domain,
                intent_subdomain=intent_subdomain,
            )
            generated = self.suggestion_engine._intent_fallback(
                category=category,
                user_query=user_query,
                response_text=response_text,
                recent_suggestions=self._recent_suggestions(conversation),
                max_items=5,
            )
        return self._bind_suggestions(
            suggestions=generated,
            conversation_id=conversation.id if conversation else None,
            parent_message_id=parent_message_id,
            active_topic=active_topic,
        )

    def _bind_suggestions(
        self,
        *,
        suggestions: list,
        conversation_id: str | None,
        parent_message_id: str | None,
        active_topic: str | None,
    ) -> list:
        bound: list = []
        for item in suggestions:
            prompt = item.prompt or item.text
            if active_topic and item.action_type == "follow_up" and active_topic.lower() not in prompt.lower():
                prompt = f"{item.text} about {active_topic}"
            bound.append(
                replace(
                    item,
                    label=item.label or item.text,
                    prompt=prompt,
                    conversation_id=conversation_id,
                    parent_message_id=parent_message_id,
                    topic=active_topic,
                )
            )
        return bound

    def _recent_suggestions(self, conversation: Conversation | None) -> list[str]:
        if not conversation:
            return []
        messages = self.conversations.list_messages(conversation_id=conversation.id, limit=12)
        recent: list[str] = []
        for item in messages[-6:]:
            metadata = item.extra_metadata if isinstance(item.extra_metadata, dict) else {}
            suggestions = metadata.get("suggestions") or []
            if not isinstance(suggestions, list):
                continue
            for suggestion in suggestions:
                if isinstance(suggestion, dict) and suggestion.get("text"):
                    recent.append(str(suggestion["text"]))
                elif isinstance(suggestion, str):
                    recent.append(suggestion)
        return recent

    def _maybe_calendar_response(self, user_id: str, message: str) -> str | None:
        normalized = message.lower()
        # Planning an itinerary or suggesting meetings is not a request to
        # access a private calendar.  Calendar access is opt-in only.
        if not self._is_explicit_google_calendar_request(normalized):
            return None

        date_specific = self._is_date_specific_calendar_request(normalized)
        target_date = self._calendar_target_date(message)
        try:
            integration_manager = IntegrationManager(self.db)
            integration_manager.sync(user_id=user_id, provider_id="google-calendar")
            metadata = integration_manager.metadata(user_id=user_id, provider_id="google-calendar")
        except Exception:
            return (
                "I could not read Google Calendar right now. Please reconnect Google Calendar from Integrations, "
                "then try again."
            )

        if metadata.get("status") != "connected":
            return "Google Calendar is not connected yet. Connect it from Integrations, then I can read your events."

        events = metadata.get("items") or []
        matched_events = self._filter_calendar_events(events, target_date) if date_specific else events
        self._direct_response_metadata = self._integration_metadata_result_set(provider_id="google-calendar", data={**metadata, "items": matched_events, "events": matched_events})
        date_label = f"{target_date.strftime('%B')} {target_date.day}, {target_date.year}"
        if not matched_events:
            return (
                f"I checked your Google Calendar. You have no events on {date_label}."
                if date_specific
                else "I checked your Google Calendar. You have no upcoming events."
            )

        lines = [
            f"Here is what I found on your Google Calendar for {date_label}:"
            if date_specific
            else "Here are your upcoming Google Calendar events, grouped by date:"
        ]
        seen: set[tuple[str, str, str, str]] = set()
        current_date: date | None = None
        for event in matched_events:
            event_date = self._calendar_event_date(event.get("start"))
            identity = (
                str(event_date or ""),
                str(event.get("start") or ""),
                str(event.get("title") or ""),
                str(event.get("location") or ""),
            )
            if identity in seen:
                continue
            seen.add(identity)

            if not date_specific and event_date != current_date:
                current_date = event_date
                lines.extend(["", f"**{self._format_calendar_date(event_date)}**"])

            all_day = bool(event.get("all_day")) or self._is_date_only_calendar_value(event.get("start"))
            start = "All day" if all_day else self._format_calendar_time(event.get("start"))
            end = "" if all_day else self._format_calendar_time(event.get("end"))
            title = event.get("title") or "Untitled event"
            location = f" - {event.get('location')}" if event.get("location") else ""
            calendar_source = ""
            if event.get("calendar_name") and not event.get("calendar_primary"):
                calendar_source = f" ({event.get('calendar_name')})"
            time_range = f"{start} - {end}" if end and end != start else start
            lines.append(f"- **{time_range}** - {title}{calendar_source}{location}")
        return "\n".join(lines)

    def _maybe_integration_response(self, user_id: str, message: str, conversation: Conversation | None = None) -> str | None:
        normalized = message.lower()
        self._direct_response_metadata = None
        intent = IntegrationIntentResolver().resolve(message)
        if intent is None:
            intent = self._intent_from_recent_integration_reference(message=message, conversation=conversation)
        if intent:
            cap_def = CAPABILITY_DEFINITIONS.get(intent.capability)
            if cap_def and cap_def[2] is False:
                return f"{self._provider_label(intent.provider)} action requires confirmation before CEASER can modify external data."
            reference_args = self._resolve_integration_reference_args(message=message, provider=intent.provider, capability=intent.capability, conversation=conversation)
            if reference_args is not None:
                intent = IntegrationIntent(
                    provider=intent.provider,
                    capability=intent.capability,
                    entities={**intent.entities, **reference_args},
                    confidence=intent.confidence,
                    needs_clarification=intent.needs_clarification,
                )
            result = IntegrationExecutionEngine(self.db).execute(
                user_id=user_id,
                provider=intent.provider,
                capability=intent.capability,
                arguments=intent.entities,
                request_id=None,
            )
            self._direct_response_metadata = self._integration_result_metadata(result)
            return self._format_integration_tool_result(result)

        provider_id = None
        label = None
        # Integrations are opt-in.  A normal question, including a contextual
        # follow-up, must never be converted into an integration request just
        # because a broad keyword happens to appear.
        if self._is_explicit_google_drive_request(normalized):
            provider_id, label = "google-drive", "Google Drive"
        elif self._is_explicit_gmail_request(normalized):
            provider_id, label = "gmail", "Gmail"
        elif self._is_explicit_google_tasks_request(normalized):
            provider_id, label = "google-tasks", "Google Tasks"
        elif self._is_explicit_google_classroom_request(normalized):
            provider_id, label = "google-classroom", "Google Classroom"
        elif re.search(r"\b(?:show|list|read|find|search|check|sync|use|summarize|summary|explain|what|who)\b.{0,90}\b(?:notion|my notion|notion page|notion pages|notion database|notion databases|notion docs|notion workspace|notion members|notion users|workspace members|workspace users|workspace context|knowledge sources)\b", normalized):
            provider_id, label = "notion", "Notion"
        elif (
            re.search(r"\b(?:show|list|read|find|search|check|sync|use|summarize|summary|explain|what|who)\b.{0,120}\b(?:github|git hub|repository|repositories|repo|repos|commit|commits|issue|issues|pull request|pull requests|prs|readme|codebase)\b", normalized)
            or re.search(r"\b(?:commit|commits|issue|issues|pull request|pull requests|pr|prs|readme)\b.{0,120}\b(?:repository|repositories|repo|repos|project|projects|codebase|github|git hub)\b", normalized)
            or re.search(r"\b(?:repository|repositories|repo|repos)\b.{0,80}\b(?:my account|connected account|visible|related)\b", normalized)
        ):
            provider_id, label = "github", "GitHub"
        if not provider_id:
            return None

        try:
            integration_manager = IntegrationManager(self.db)
            integration_manager.sync(user_id=user_id, provider_id=provider_id)
            metadata = integration_manager.metadata(user_id=user_id, provider_id=provider_id)
        except Exception:
            return f"I could not read {label} right now. Please reconnect {label} from Integrations, then try again."

        if metadata.get("status") != "connected":
            return f"{label} is not connected yet. Connect it from Integrations, then I can read it."

        items = metadata.get("items") or []
        if not items:
            return f"I synced {label}. I did not find any recent items to show."

        if provider_id == "notion":
            return self._format_notion_response(message=message, normalized=normalized, metadata=metadata, items=items)
        if provider_id == "github":
            return self._format_github_response(message=message, normalized=normalized, metadata=metadata, items=items)

        self._direct_response_metadata = self._integration_metadata_result_set(provider_id=provider_id, data=metadata)
        lines = [f"I synced {label}. Here are the latest items:"]
        for index, item in enumerate(items[:8], start=1):
            title = (
                item.get("title")
                or item.get("subject")
                or item.get("name")
                or item.get("course_title")
                or "Untitled"
            )
            detail = item.get("from") or item.get("modified_time") or item.get("due") or item.get("due_date") or item.get("course") or item.get("status") or ""
            lines.append(f"{index}. {title}{f' - {detail}' if detail else ''}")
        return "\n".join(lines)

    def _intent_from_recent_integration_reference(self, *, message: str, conversation: Conversation | None) -> IntegrationIntent | None:
        if not conversation:
            return None
        messages = self.conversations.list_recent_messages(conversation_id=conversation.id, limit=12)
        resolved = resolve_reference(message, latest_result_sets(messages))
        if not resolved:
            return None
        provider = str(resolved.result_set.get("provider") or "")
        if provider == "gmail":
            return IntegrationIntent(provider="gmail", capability="email.get_message", entities={"message_id": str(resolved.item.get("id") or "")}, confidence=0.8)
        if provider == "google-drive":
            return IntegrationIntent(provider="google-drive", capability="drive.get_file_content", entities={"file_id": str(resolved.item.get("id") or "")}, confidence=0.8)
        if provider == "github" and resolved.item.get("full_name"):
            return IntegrationIntent(provider="github", capability="github.get_readme", entities={"repository_query": str(resolved.item["full_name"])}, confidence=0.7)
        if provider == "google-calendar":
            return IntegrationIntent(provider="google-calendar", capability="calendar.find_event", entities={"query": str(resolved.item.get("title") or "")}, confidence=0.7)
        return None

    def _provider_label(self, provider: str) -> str:
        return {
            "gmail": "Gmail",
            "google-calendar": "Google Calendar",
            "google-drive": "Google Drive",
            "google-tasks": "Google Tasks",
            "google-classroom": "Google Classroom",
            "notion": "Notion",
            "github": "GitHub",
        }.get(provider, provider.title())

    def _resolve_integration_reference_args(self, *, message: str, provider: str, capability: str, conversation: Conversation | None) -> dict[str, str] | None:
        if not conversation:
            return None
        messages = self.conversations.list_recent_messages(conversation_id=conversation.id, limit=12)
        resolved = resolve_reference(message, latest_result_sets(messages, provider=provider), provider=provider)
        if not resolved:
            return None
        item = resolved.item
        if capability == "email.get_message" and item.get("id"):
            return {"message_id": str(item["id"])}
        if capability == "drive.get_file_content" and item.get("id"):
            return {"file_id": str(item["id"])}
        if provider == "github" and item.get("full_name"):
            return {"repository_query": str(item["full_name"])}
        if provider == "notion" and item.get("title"):
            return {"query": str(item["title"])}
        if provider == "google-calendar" and item.get("title"):
            return {"query": str(item["title"])}
        if provider == "google-tasks" and item.get("title"):
            return {"query": str(item["title"])}
        return None

    def _consume_direct_response_metadata(self) -> dict | None:
        metadata = self._direct_response_metadata
        self._direct_response_metadata = None
        return metadata

    def _integration_result_metadata(self, result: IntegrationToolResult) -> dict | None:
        if result.status != "completed":
            return None
        result_set = build_result_set(provider=result.provider, capability=result.capability, data=result.data)
        if not result_set:
            return None
        return {"integration_result_sets": [result_set]}

    def _integration_metadata_result_set(self, *, provider_id: str, data: dict) -> dict | None:
        capabilities = [capability for capability, definition in CAPABILITY_DEFINITIONS.items() if definition[0] == provider_id]
        capability = capabilities[0] if capabilities else f"{provider_id}.metadata"
        result_set = build_result_set(provider=provider_id, capability=capability, data=data)
        if not result_set:
            return None
        return {"integration_result_sets": [result_set]}

    def _format_integration_tool_result(self, result: IntegrationToolResult) -> str:
        if result.status == "not_connected":
            label = self._provider_label(result.provider)
            return f"{label} is not connected yet. Connect it from Integrations, then I can read it."
        if result.status == "auth_failed":
            label = self._provider_label(result.provider)
            return result.summary or f"{label} needs to be reconnected before CEASER can read it."
        if result.status in {"provider_error", "failed"}:
            label = self._provider_label(result.provider)
            return result.summary or f"I could not read {label} right now. Please try again later or reconnect it from Integrations."
        if result.status != "completed":
            return result.summary or "I could not complete that integration action right now."

        data = result.data
        if result.capability == "email.read_emails":
            messages = data.get("messages") or data.get("items") or []
            if not messages:
                return "I checked Gmail, but I could not see matching messages."
            lines = ["I checked Gmail. These messages are visible:"]
            for index, message in enumerate(messages[:12], start=1):
                detail = message.get("from") or message.get("date") or ""
                lines.append(f"{index}. {message.get('subject') or '(No subject)'}" + (f" - {detail}" if detail else ""))
            return "\n".join(lines)

        if result.capability == "email.get_message":
            message = data.get("message") or {}
            status = data.get("content_status")
            if status == "ambiguous":
                messages = data.get("messages") or data.get("items") or []
                lines = ["I found multiple Gmail messages. Choose one before I read the body:"]
                for index, item in enumerate(messages[:10], start=1):
                    detail = item.get("from") or item.get("date") or ""
                    lines.append(f"{index}. {item.get('subject') or '(No subject)'}" + (f" - {detail}" if detail else ""))
                return "\n".join(lines)
            if status != "ok" or not message.get("body"):
                return data.get("summary") or "I found the Gmail message, but Gmail did not return readable body content."
            return "\n".join([f"I read this Gmail message: {message.get('subject') or '(No subject)'}", "", str(message.get("body") or "")[:1600]])

        if result.capability == "drive.search_files":
            files = data.get("files") or data.get("items") or []
            if not files:
                return "I searched Google Drive, but I could not find matching files."
            lines = ["I searched Google Drive and found:"]
            for index, file in enumerate(files[:12], start=1):
                detail = file.get("mime_type") or file.get("modified_time") or ""
                lines.append(f"{index}. {file.get('name') or 'Untitled'}" + (f" - {detail}" if detail else ""))
            return "\n".join(lines)

        if result.capability == "drive.get_file_content":
            file = data.get("file") or {}
            status = data.get("content_status")
            if status == "ambiguous":
                files = data.get("files") or data.get("items") or []
                lines = ["I found multiple Google Drive files. Choose one before I read the content:"]
                for index, item in enumerate(files[:10], start=1):
                    lines.append(f"{index}. {item.get('name') or 'Untitled'}")
                return "\n".join(lines)
            if status != "ok" or not data.get("content"):
                return data.get("summary") or "I found the Drive file, but it did not contain readable text."
            return "\n".join([f"I read this Google Drive file: {file.get('name') or 'Untitled'}", "", str(data.get("content") or "")[:1800]])

        if result.capability == "calendar.find_event":
            events = data.get("events") or data.get("items") or []
            if not events:
                return "I checked Google Calendar, but I did not find matching events."
            lines = ["I checked Google Calendar and found:"]
            for index, event in enumerate(events[:12], start=1):
                start = event.get("start") or "time not shown"
                location = f" - {event.get('location')}" if event.get("location") else ""
                lines.append(f"{index}. {start} - {event.get('title') or event.get('summary') or 'Untitled event'}{location}")
            return "\n".join(lines)

        if result.capability == "github.list_repositories":
            repos = data.get("repositories") or []
            if not repos:
                return "I checked your connected GitHub account, but I could not see any repositories."
            if any("has_readme" in repo for repo in repos):
                lines = ["I checked your connected GitHub account. README availability:"]
                for index, repo in enumerate(repos[:20], start=1):
                    status = "README found" if repo.get("has_readme") else "No README found"
                    language = f" - {repo.get('language')}" if repo.get("language") else ""
                    lines.append(f"{index}. {repo.get('full_name') or repo.get('name')}{language} - {status}")
                return "\n".join(lines)
            lines = ["I checked your connected GitHub account. These repositories are visible:"]
            lines.extend(self._github_repo_line(index, repo) for index, repo in enumerate(repos[:12], start=1))
            return "\n".join(lines)

        if result.capability == "github.resolve_repository":
            repos = data.get("repositories") or []
            query = data.get("query") or "your search"
            if not repos:
                return f"I searched your connected GitHub repositories for \"{query}\", but I could not find a matching visible repository."
            lines = [f"I searched your connected GitHub repositories for \"{query}\" and found:"]
            lines.extend(self._github_repo_line(index, repo) for index, repo in enumerate(repos[:8], start=1))
            return "\n".join(lines)

        if result.capability == "github.summarize_repositories":
            return self._summarize_github_repositories(metadata={}, items=data.get("repositories") or [])

        if result.capability == "github.get_readme":
            repo = data.get("repository") or {}
            readme = data.get("readme") or ""
            if not readme:
                return f"I found {repo.get('full_name') or repo.get('name')}, but I could not read a README from the visible repository data."
            return "\n".join([f"I found {repo.get('full_name') or repo.get('name')} and read its README:", "", readme[:1200]])

        if result.capability == "github.list_commits":
            repo = data.get("repository") or {}
            commits = data.get("commits") or []
            if not commits:
                return f"I found {repo.get('full_name') or repo.get('name')}, but I could not see recent commits."
            lines = [f"Recent commits for {repo.get('full_name') or repo.get('name')}:"]
            lines.extend(f"{index}. {commit.get('message') or 'Commit'} ({commit.get('sha')})" for index, commit in enumerate(commits[:10], start=1))
            return "\n".join(lines)

        if result.capability == "github.list_issues":
            repo = data.get("repository") or {}
            issues = data.get("issues") or []
            if not issues:
                return f"I found {repo.get('full_name') or repo.get('name')}. There are no open issues visible to this connection."
            lines = [f"Open issues for {repo.get('full_name') or repo.get('name')}:"]
            lines.extend(f"{index}. #{issue.get('number')}: {issue.get('title')}" for index, issue in enumerate(issues[:10], start=1))
            return "\n".join(lines)

        if result.capability == "github.list_pull_requests":
            repo = data.get("repository") or {}
            pull_requests = data.get("pull_requests") or []
            if not pull_requests:
                return f"I found {repo.get('full_name') or repo.get('name')}. There are no open pull requests visible to this connection."
            lines = [f"Open pull requests for {repo.get('full_name') or repo.get('name')}:"]
            lines.extend(f"{index}. #{pr.get('number')}: {pr.get('title')}" for index, pr in enumerate(pull_requests[:10], start=1))
            return "\n".join(lines)

        if result.capability == "notion.list_pages":
            pages = data.get("pages") or []
            if not pages:
                return "I checked Notion, but I could not see matching pages."
            lines = ["I checked Notion. These pages are visible:"]
            lines.extend(f"{index}. {page.get('title') or 'Untitled'}" for index, page in enumerate(pages[:12], start=1))
            return "\n".join(lines)

        if result.capability == "notion.list_databases":
            databases = data.get("databases") or []
            if not databases:
                return "I checked Notion, but I could not see matching databases."
            lines = ["I checked Notion. These databases are visible:"]
            lines.extend(f"{index}. {db.get('title') or 'Untitled'}" for index, db in enumerate(databases[:12], start=1))
            return "\n".join(lines)

        if result.capability == "notion.list_tasks":
            return self._format_notion_task_tool_result(data)

        if result.capability == "notion.list_members":
            members = data.get("members") or []
            if not members:
                return "I checked Notion, but no workspace members are visible to the CEASER integration."
            lines = ["Notion workspace members visible to CEASER:"]
            for index, member in enumerate(members[:25], start=1):
                name = member.get("name") or "Unnamed user"
                email = member.get("email")
                member_type = member.get("type")
                details = [value for value in (email, member_type) if value]
                lines.append(f"{index}. {name}" + (f" - {' - '.join(details)}" if details else ""))
            return "\n".join(lines)

        if result.capability == "notion.create_task":
            task = data.get("task") or {}
            lines = [
                "Created the Notion task.",
                "",
                f"Task: {task.get('title') or 'Untitled task'}",
                f"Database: {task.get('database') or 'Tasks'}",
            ]
            if task.get("assignee_query"):
                lines.append(f"Assignee: {task.get('assignee_query')}")
            if task.get("status"):
                lines.append(f"Status: {task.get('status')}")
            if task.get("due"):
                lines.append(f"Due: {task.get('due')}")
            if task.get("url"):
                lines.append(f"Notion URL: {task.get('url')}")
            return "\n".join(lines)

        if result.capability == "notion.summarize_workspace":
            return self._format_notion_workspace_tool_result(data)

        return result.summary or "Integration action completed."

    def _github_repo_line(self, index: int, repo: dict) -> str:
        privacy = "private" if repo.get("private") else "public"
        language = f" - {repo.get('language')}" if repo.get("language") else ""
        description = f" - {repo.get('description')}" if repo.get("description") else ""
        return f"{index}. {repo.get('full_name') or repo.get('name')} ({privacy}){language}{description}"

    def _format_notion_task_tool_result(self, data: dict) -> str:
        tasks = data.get("tasks") or []
        if not tasks:
            return "I checked Notion, but I could not see task rows. Make sure the Tasks database is shared with CEASER."
        lines = ["I checked Notion Tasks. These task assignments are visible:"]
        for index, task in enumerate(tasks[:12], start=1):
            props = task.get("properties") if isinstance(task.get("properties"), dict) else {}
            assignees = self._notion_people_value(props)
            status = self._notion_named_value(props, ("status", "state", "stage", "progress"))
            due = self._notion_named_value(props, ("due", "deadline", "date", "target"))
            parts = [str(task.get("title") or "Untitled task")]
            parts.append(f"assigned to {assignees}" if assignees else "unassigned")
            if status:
                parts.append(f"status: {status}")
            if due:
                parts.append(f"due: {due}")
            if task.get("database"):
                parts.append(f"database: {task.get('database')}")
            lines.append(f"{index}. " + " - ".join(parts))
        users = data.get("users") or []
        if users:
            lines.extend(["", "Workspace members visible:"])
            for user in users[:8]:
                name = user.get("name") or "Unnamed user"
                email = user.get("email")
                lines.append(f"- {name}" + (f" - {email}" if email else ""))
        return "\n".join(lines)

    def _format_notion_workspace_tool_result(self, data: dict) -> str:
        pages = data.get("pages") or []
        databases = data.get("databases") or []
        users = data.get("users") or []
        lines = [
            "I checked your Notion workspace and summarized the visible structure.",
            "",
            f"Connected workspace: {data.get('workspace') or 'Notion workspace'}",
            f"Visible databases: {len(databases)}",
            f"Visible pages: {len(pages)}",
            f"Visible members: {len(users)}",
        ]
        if databases:
            lines.extend(["", "Main databases:"])
            lines.extend(f"- {item.get('title') or 'Untitled'}" for item in databases[:8])
        if pages:
            lines.extend(["", "Recent pages:"])
            lines.extend(f"- {item.get('title') or 'Untitled'}" for item in pages[:8])
        return "\n".join(lines)

    def _format_github_response(self, *, message: str, normalized: str, metadata: dict, items: list[dict]) -> str:
        query = self._github_query(message)
        matched_repos = self._match_github_repos(items, query) if query else []
        repos = matched_repos or items

        if re.search(r"\b(?:commit|commits|changes|recent changes)\b", normalized):
            lines = ["I synced GitHub. Here are recent commits I can see:"]
            count = 0
            for repo in repos[:6]:
                for commit in repo.get("commits") or []:
                    count += 1
                    lines.append(f"{count}. {repo.get('full_name')}: {commit.get('message') or 'Commit'} ({commit.get('sha')})")
                    if count >= 10:
                        return "\n".join(lines)
            return "\n".join(lines) if count else "I synced GitHub, but I could not see recent commits in the visible repositories."

        if re.search(r"\b(?:issue|issues)\b", normalized):
            lines = ["I synced GitHub. Here are open issues I can see:"]
            count = 0
            for repo in repos[:6]:
                for issue in repo.get("issues") or []:
                    count += 1
                    lines.append(f"{count}. {repo.get('full_name')} #{issue.get('number')}: {issue.get('title')}")
                    if count >= 10:
                        return "\n".join(lines)
            return "\n".join(lines) if count else "I synced GitHub. I did not find open issues in the visible repositories."

        if re.search(r"\b(?:pull request|pull requests|pr|prs)\b", normalized):
            lines = ["I synced GitHub. Here are open pull requests I can see:"]
            count = 0
            for repo in repos[:6]:
                for pull_request in repo.get("pull_requests") or []:
                    count += 1
                    lines.append(f"{count}. {repo.get('full_name')} #{pull_request.get('number')}: {pull_request.get('title')}")
                    if count >= 10:
                        return "\n".join(lines)
            return "\n".join(lines) if count else "I synced GitHub. I did not find open pull requests in the visible repositories."

        if re.search(r"\b(?:readme|explain|codebase|repository|repo)\b", normalized) and query and matched_repos:
            repo = matched_repos[0]
            lines = [
                f"I synced GitHub and found {repo.get('full_name')}.",
                f"Description: {repo.get('description') or 'No description provided.'}",
                f"Primary language: {repo.get('language') or 'Not specified'}",
            ]
            if repo.get("readme"):
                lines.extend(["", "README preview:", repo.get("readme")[:900]])
            commits = repo.get("commits") or []
            if commits:
                lines.extend(["", "Recent commits:"])
                lines.extend(f"- {commit.get('message') or 'Commit'}" for commit in commits[:5])
            return "\n".join(lines)

        if query and matched_repos:
            lines = [f"I searched your connected GitHub repositories for \"{query}\" and found:"]
            for index, repo in enumerate(matched_repos[:8], start=1):
                privacy = "private" if repo.get("private") else "public"
                language = f" - {repo.get('language')}" if repo.get("language") else ""
                description = f" - {repo.get('description')}" if repo.get("description") else ""
                lines.append(f"{index}. {repo.get('full_name') or repo.get('name')} ({privacy}){language}{description}")
            return "\n".join(lines)

        if query and not matched_repos:
            return f"I searched your connected GitHub repositories for \"{query}\", but I could not find a matching visible repository."

        if re.search(r"\b(?:summarize|summary|overview|working on|projects)\b", normalized):
            return self._summarize_github_repositories(metadata=metadata, items=items)

        lines = [f"I synced GitHub for {metadata.get('login') or metadata.get('account_email') or 'your account'}. These repositories are visible:"]
        for index, repo in enumerate(items[:10], start=1):
            privacy = "private" if repo.get("private") else "public"
            language = f" - {repo.get('language')}" if repo.get("language") else ""
            lines.append(f"{index}. {repo.get('full_name') or repo.get('name')} ({privacy}){language}")
        return "\n".join(lines)

    def _github_query(self, message: str) -> str | None:
        cleaned = re.sub(r"\b(?:github|git hub|my|repository|repositories|repo|repos|commit|commits|issue|issues|pull|request|requests|prs|readme|codebase|read|find|search|show|list|summarize|summary|explain|use|check|sync|what|are|is|connected|to|from|in|account|visible|related|about|called|named|project|projects)\b", " ", message, flags=re.I)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" .?!:\"'")
        return cleaned if len(cleaned) >= 3 else None

    def _match_github_repos(self, items: list[dict], query: str) -> list[dict]:
        needle = query.lower()
        compact_needle = re.sub(r"[^a-z0-9]", "", needle)
        query_tokens = [token for token in re.findall(r"[a-z0-9]+", needle) if len(token) >= 3]
        scored: list[tuple[int, dict]] = []
        for item in items:
            haystack = " ".join(
                [
                    str(item.get("name") or ""),
                    str(item.get("full_name") or ""),
                    str(item.get("description") or ""),
                    str(item.get("language") or ""),
                    str(item.get("readme") or ""),
                ]
            ).lower()
            compact_haystack = re.sub(r"[^a-z0-9]", "", haystack)
            score = 0
            if needle and needle in haystack:
                score += 10
            if compact_needle and compact_needle in compact_haystack:
                score += 10
            score += sum(3 for token in query_tokens if token in haystack or token in compact_haystack)
            if score:
                scored.append((score, item))
        return [item for _, item in sorted(scored, key=lambda pair: pair[0], reverse=True)]

    def _summarize_github_repositories(self, *, metadata: dict, items: list[dict]) -> str:
        languages: dict[str, int] = {}
        public_count = 0
        private_count = 0
        for repo in items:
            if repo.get("private"):
                private_count += 1
            else:
                public_count += 1
            language = repo.get("language") or "Unspecified"
            languages[language] = languages.get(language, 0) + 1
        top_languages = ", ".join(f"{language} ({count})" for language, count in sorted(languages.items(), key=lambda item: item[1], reverse=True)[:5])
        lines = [
            f"I synced GitHub for {metadata.get('login') or metadata.get('account_email') or 'your account'} and summarized the visible repositories.",
            "",
            f"Visible repositories: {len(items)}",
            f"Public: {public_count}",
            f"Private: {private_count}",
            f"Main languages: {top_languages or 'Not specified'}",
            "",
            "Repository highlights:",
        ]
        for repo in items[:8]:
            detail = repo.get("description") or (repo.get("readme") or "").splitlines()[0:1]
            if isinstance(detail, list):
                detail = detail[0] if detail else ""
            language = f" - {repo.get('language')}" if repo.get("language") else ""
            lines.append(f"- {repo.get('full_name') or repo.get('name')}{language}: {detail or 'No summary text available from GitHub.'}")
        lines.extend(
            [
                "",
                "You can ask me to explain a specific repository, summarize its README, show commits, show open issues, or show open pull requests.",
            ]
        )
        return "\n".join(lines)

    def _format_notion_response(self, *, message: str, normalized: str, metadata: dict, items: list[dict]) -> str:
        databases = [item for item in items if item.get("object") == "database"]
        pages = [item for item in items if item.get("object") == "page"]
        users = metadata.get("users") or []
        query = self._notion_query(message)
        matched_items = self._match_notion_items(items, query) if query else []

        if re.search(r"\b(?:task|tasks|taks|takses|todo|to-do|assigned|assignee|assignment|owner|owners)\b", normalized):
            task_response = self._format_notion_tasks_response(items=items, users=users)
            if task_response:
                return task_response

        if re.search(r"\b(?:member|members|user|users|people|person|team)\b", normalized):
            if not users:
                return "I synced Notion, but Notion did not return visible workspace members for this connection."
            lines = ["I synced Notion. These workspace users are visible:"]
            for index, user in enumerate(users[:15], start=1):
                name = user.get("name") or "Unnamed user"
                email = f" - {user.get('email')}" if user.get("email") else ""
                user_type = f" ({user.get('type')})" if user.get("type") else ""
                lines.append(f"{index}. {name}{email}{user_type}")
            return "\n".join(lines)

        if re.search(r"\b(?:list|show|what|which)\b.{0,60}\b(?:database|databases)\b", normalized):
            if not databases:
                return "I synced Notion. I could not see any databases in the recent accessible workspace items."
            lines = ["I synced Notion. These databases are visible:"]
            for index, item in enumerate(databases[:10], start=1):
                props = item.get("properties") or []
                detail = f" - properties: {', '.join(props[:6])}" if props else ""
                lines.append(f"{index}. {item.get('title') or 'Untitled'}{detail}")
            return "\n".join(lines)

        if re.search(r"\b(?:list|show|what|which)\b.{0,60}\b(?:page|pages|docs|documents)\b", normalized):
            if not pages:
                return "I synced Notion. I could not see any pages in the recent accessible workspace items."
            lines = ["I synced Notion. These pages are visible:"]
            for index, item in enumerate(pages[:10], start=1):
                edited = item.get("last_edited_time")
                lines.append(f"{index}. {item.get('title') or 'Untitled'}{f' - edited {edited}' if edited else ''}")
            return "\n".join(lines)

        if query and matched_items:
            lines = [f"I searched your visible Notion context for \"{query}\" and found:"]
            for index, item in enumerate(matched_items[:6], start=1):
                title = item.get("title") or "Untitled"
                object_type = item.get("object") or "item"
                excerpt = item.get("excerpt") or ""
                props = item.get("properties") or []
                detail = excerpt[:260] if excerpt else f"Properties: {', '.join(props[:8])}" if props else ""
                lines.append(f"{index}. {title} - {object_type}{f': {detail}' if detail else ''}")
            return "\n".join(lines)

        if re.search(r"\b(?:summarize|summary|context|what you can see|overview|workspace context)\b", normalized):
            database_titles = [item.get("title") or "Untitled" for item in databases[:6]]
            page_titles = [item.get("title") or "Untitled" for item in pages[:6]]
            excerpts = [f"{item.get('title') or 'Untitled'}: {item.get('excerpt')}" for item in pages if item.get("excerpt")]
            lines = [
                "I synced your Notion workspace and can see a lightweight workspace overview.",
                "",
                f"Connected workspace: {metadata.get('workspace_name') or 'Notion workspace'}",
                f"Visible items: {len(items)} recent items",
                f"Databases: {len(databases)}",
                f"Pages: {len(pages)}",
                f"Workspace users visible: {len(users)}",
            ]
            if database_titles:
                lines.extend(["", "Main databases I can see:"])
                lines.extend(f"- {title}" for title in database_titles)
            if page_titles:
                lines.extend(["", "Recent pages I can see:"])
                lines.extend(f"- {title}" for title in page_titles)
            if excerpts:
                lines.extend(["", "Readable page context:"])
                lines.extend(f"- {excerpt[:240]}" for excerpt in excerpts[:4])
            lines.extend(
                [
                    "",
                    "What this suggests:",
                    "- Your Notion workspace appears organized around tasks, documents, meetings, and projects.",
                    "- CEASER can use this connection to identify visible pages and databases.",
                    "- For deeper answers, ask CEASER to read or summarize a specific visible Notion page.",
                ]
            )
            return "\n".join(lines)

        if re.search(r"\b(?:read|explain|summarize)\b", normalized):
            readable_pages = [item for item in pages if item.get("excerpt")]
            if readable_pages:
                lines = ["I synced Notion and read the available page excerpts:"]
                for index, item in enumerate(readable_pages[:5], start=1):
                    lines.append(f"{index}. {item.get('title') or 'Untitled'}: {item.get('excerpt')[:420]}")
                return "\n".join(lines)
            return "I synced Notion and found visible pages, but Notion did not return readable block text for those recent pages."

        lines = ["I synced Notion. Here are the latest visible items:"]
        for index, item in enumerate(items[:8], start=1):
            title = item.get("title") or "Untitled"
            detail = item.get("object") or item.get("last_edited_time") or ""
            lines.append(f"{index}. {title}{f' - {detail}' if detail else ''}")
        return "\n".join(lines)

    def _notion_query(self, message: str) -> str | None:
        cleaned = re.sub(r"\b(?:notion|my|workspace|context|page|pages|database|databases|docs|documents|read|find|search|show|list|summarize|summary|explain|use|check|sync|what|are|is|connected|to|from|in|account|ceaser)\b", " ", message, flags=re.I)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" .?!:\"'")
        return cleaned if len(cleaned) >= 3 else None

    def _match_notion_items(self, items: list[dict], query: str) -> list[dict]:
        needle = query.lower()
        matches = []
        for item in items:
            haystack = " ".join(
                [
                    str(item.get("title") or ""),
                    str(item.get("object") or ""),
                    str(item.get("excerpt") or ""),
                    " ".join(item.get("properties") or []),
                ]
            ).lower()
            if needle in haystack:
                matches.append(item)
        return matches

    def _format_notion_tasks_response(self, *, items: list[dict], users: list[dict]) -> str | None:
        task_databases = [
            item
            for item in items
            if item.get("object") == "database"
            and re.search(r"\b(?:task|tasks|todo|to-do|assignment|assignments)\b", str(item.get("title") or ""), re.I)
        ]
        rows = []
        for database in task_databases:
            for row in database.get("rows") or []:
                if isinstance(row, dict):
                    rows.append(row)
        if not task_databases:
            rows = [
                row
                for item in items
                if item.get("object") == "database"
                for row in (item.get("rows") or [])
                if isinstance(row, dict) and self._looks_like_notion_task(row)
            ]
        if not rows and task_databases:
            database = task_databases[0]
            props = database.get("properties") or []
            detail = f" Its visible properties are: {', '.join(props[:10])}." if props else ""
            return f"I found your Notion Tasks database, but Notion did not return visible task rows for this connection.{detail}"
        if not rows:
            return "I synced Notion, but I could not see task rows in the visible workspace items. Make sure the Tasks database is shared with CEASER."

        lines = ["I synced Notion Tasks. Here are the visible task assignments:"]
        for index, row in enumerate(rows[:12], start=1):
            props = row.get("properties") if isinstance(row.get("properties"), dict) else {}
            assignees = self._notion_people_value(props)
            status = self._notion_named_value(props, ("status", "state", "stage", "progress"))
            due = self._notion_named_value(props, ("due", "deadline", "date", "target"))
            parts = [str(row.get("title") or "Untitled task")]
            if assignees:
                parts.append(f"assigned to {assignees}")
            else:
                parts.append("unassigned")
            if status:
                parts.append(f"status: {status}")
            if due:
                parts.append(f"due: {due}")
            database = row.get("database")
            if database:
                parts.append(f"database: {database}")
            lines.append(f"{index}. " + " - ".join(parts))

        if users:
            lines.extend(["", "Workspace members visible to this connection:"])
            for user in users[:8]:
                email = f" - {user.get('email')}" if user.get("email") else ""
                lines.append(f"- {user.get('name') or 'Unnamed user'}{email}")
        return "\n".join(lines)

    def _looks_like_notion_task(self, row: dict) -> bool:
        props = row.get("properties") if isinstance(row.get("properties"), dict) else {}
        haystack = " ".join([str(row.get("title") or ""), " ".join(props.keys())]).lower()
        return any(term in haystack for term in ("task", "todo", "to-do", "status", "assignee", "assigned", "owner", "due", "deadline"))

    def _notion_people_value(self, props: dict) -> str:
        people = []
        for name, value in props.items():
            if not re.search(r"\b(?:assignee|assigned|owner|person|people|member|responsible)\b", name, re.I):
                continue
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        label = item.get("name") or item.get("email")
                        if label:
                            people.append(str(label))
                    elif isinstance(item, str):
                        people.append(item)
            elif isinstance(value, str):
                people.append(value)
        return ", ".join(dict.fromkeys(people))

    def _notion_named_value(self, props: dict, names: tuple[str, ...]) -> str | None:
        for name, value in props.items():
            lowered = name.lower()
            if any(token in lowered for token in names):
                if isinstance(value, list):
                    simple = [str(item.get("name") if isinstance(item, dict) else item) for item in value]
                    return ", ".join(item for item in simple if item)
                if isinstance(value, (str, int, float, bool)):
                    return str(value)
        return None

    def _maybe_project_members_response(self, user_id: str, message: str) -> str | None:
        normalized = message.lower()
        if "project" not in normalized or not re.search(r"\b(member|members|team|collaborator|collaborators|who is working|who are working)\b", normalized):
            return None

        projects = self.db.query(Project).filter(Project.user_id == user_id).order_by(Project.created_at.desc()).all()
        if not projects:
            return "You do not have any CEASER projects yet. Create a project first, then I can show its members."

        project = self._match_project_from_message(projects, message)
        if not project:
            names = ", ".join(item.name for item in projects[:8])
            return f"Which project should I check? Your current projects are: {names}."

        ProjectService(self.db)._ensure_owner_member(project)
        self.db.commit()
        members = (
            self.db.query(ProjectMember)
            .filter(ProjectMember.project_id == project.id, ProjectMember.status != "removed")
            .order_by(ProjectMember.created_at.asc())
            .all()
        )
        if not members:
            return f"{project.name} does not have any listed members yet."

        lines = [f"Here are the members in {project.name}:"]
        for index, member in enumerate(members, start=1):
            display = member.name or member.email
            email = f" - {member.email}" if member.name else ""
            lines.append(f"{index}. {display}{email} ({member.role}, {member.status})")
        return "\n".join(lines)

    def _match_project_from_message(self, projects: list[Project], message: str) -> Project | None:
        normalized = message.lower()
        for project in projects:
            if project.name.lower() in normalized:
                return project
        cleaned = re.sub(r"\b(?:who|are|is|the|members?|team|collaborators?|in|of|my|project|check|show|list)\b", " ", normalized)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if cleaned:
            for project in projects:
                project_words = set(project.name.lower().split())
                cleaned_words = set(cleaned.split())
                if project_words and len(project_words & cleaned_words) / max(len(project_words), 1) >= 0.5:
                    return project
        return projects[0] if len(projects) == 1 else None

    def _is_explicit_google_calendar_request(self, message: str) -> bool:
        from app.services.orchestrator.knowledge_router import is_explicit_calendar_request

        return is_explicit_calendar_request(message)

    def _is_date_specific_calendar_request(self, message: str) -> bool:
        if re.search(r"\b(?:today|tomorrow)\b", message):
            return True
        if re.search(r"\b(?:january|jan|february|feb|march|mar|april|apr|may|june|jun|july|jul|august|aug|september|sept|sep|october|oct|november|nov|december|dec)\s+\d{1,2}", message):
            return True
        return bool(re.search(r"\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b", message))

    def _is_explicit_google_drive_request(self, message: str) -> bool:
        drive_reference = bool(re.search(r"\b(?:google drive|my drive|drive (?:file|files|document|documents|folder|folders)|my files)\b", message))
        data_action = bool(re.search(r"\b(?:read|find|search|open|summarize|use|show|list|look up|check|retrieve|scan)\b", message))
        return drive_reference and data_action

    def _is_explicit_gmail_request(self, message: str) -> bool:
        gmail_reference = bool(re.search(r"\b(?:gmail|my inbox|my emails?|my mail|my unread emails?|unread emails?)\b", message))
        data_action = bool(re.search(r"\b(?:read|find|search|show|list|check|sync)\b", message))
        return gmail_reference and data_action

    def _is_explicit_google_tasks_request(self, message: str) -> bool:
        task_reference = bool(re.search(r"\b(?:google tasks|my tasks|my todo|my to-do|pending tasks)\b", message))
        data_action = bool(re.search(r"\b(?:what|which|show|list|read|find|check|sync|open)\b", message))
        return task_reference and data_action

    def _is_explicit_google_classroom_request(self, message: str) -> bool:
        classroom_reference = bool(re.search(r"\b(?:google classroom|classroom assignments|my assignments|my coursework|my courses)\b", message))
        data_action = bool(re.search(r"\b(?:what|which|show|list|read|find|check|sync|open)\b", message))
        return classroom_reference and data_action

    def _maybe_identity_memory_response(self, user_id: str, message: str) -> str | None:
        normalized = message.strip()
        lower = normalized.lower()
        if not re.search(
            r"\b(remember|my name is|i am your founder|i'm your founder|who am i|who i am|what is my name|what's my name|who is your founder|your founder|founder of ceaser|who founded ceaser|who owns ceaser|who owns you|version|who are you|what are you|what is ceaser|what is ceaser os|what can you do|what is your purpose|who built you|who created you|who made you|who built ceaser|who created ceaser|who made ceaser|your name)\b",
            lower,
        ):
            return None

        stored = []
        name_match = re.search(r"\bmy name is ([A-Za-z][A-Za-z0-9 ._-]+?)(?:,| and |\.|$)", normalized, flags=re.I)
        founder_match = re.search(r"\bi (?:am|'m) your founder\b|\byour founder\b", normalized, flags=re.I)
        if name_match:
            name = name_match.group(1).strip()
            stored.extend(self.memory_capture.capture(user_id=user_id, message=f"My name is {name}."))
        if founder_match:
            stored.extend(self.memory_capture.capture(user_id=user_id, message="Remember that user is CEASER founder."))

        if stored or lower.startswith("remember"):
            if not stored:
                stored.extend(self.memory_capture.capture(user_id=user_id, message=message))
            facts = []
            if name_match:
                facts.append(f"your name is {name_match.group(1).strip()}")
            if founder_match:
                facts.append("you are my founder")
            detail = " and ".join(facts) if facts else "that"
            return f"Got it. I will remember {detail}."

        memories = self.memory_retriever.retrieve_relevant_memories(user_id=user_id, query=message)
        identity_memory_text = self._identity_memory_text(user_id)
        memory_text = " ".join([identity_memory_text, *[item.get("content", "") for item in memories]])
        profile_name = self._profile_display_name(user_id)
        user_name = profile_name or self._extract_memory_value(memory_text, r"User name is ([A-Za-z][A-Za-z0-9 ._-]+)")
        is_founder = bool(re.search(r"User is CEASER founder|user is .*founder", memory_text, flags=re.I))

        if "version" in lower:
            return "I am CEASER OS v1.0.0."
        if re.search(r"\b(who are you|what are you|what is ceaser|what is ceaser os|your name)\b", lower):
            return (
                "I am CEASER OS, your personal AI operating system. I help with chat, research, memory, files, "
                "documents, agents, workflows, desktop actions, voice commands, and daily productivity."
            )
        if re.search(r"\b(what can you do|what is your purpose)\b", lower):
            return (
                "I can help you research topics, remember important context, summarize files, create documents, "
                "manage projects, work with CEASER agents, run desktop actions, answer from your account context, "
                "and support voice-first workflows."
            )
        if re.search(r"\b(who built you|who created you|who made you|who built ceaser|who created ceaser|who made ceaser|who founded ceaser|founder of ceaser|who owns ceaser|who owns you)\b", lower):
            return "I was created by Akshay Dosapati as part of the CEASER personal AI operating system."
        if re.search(r"\bwho is your founder\b|\byour founder\b", lower):
            if is_founder and user_name:
                return f"My founder is {user_name}."
            if is_founder:
                return "You are my founder."
            return "My founder is Akshay Dosapati."
        if re.search(r"\bwho am i\b|\bwho i am\b|\bwhat is my name\b|\bwhat's my name\b", lower):
            resolved_name = user_name or "Akshay Dosapati"
            if is_founder:
                return f"You are {resolved_name}, my founder."
            return f"Your name is {resolved_name}."
        return None

    def _profile_display_name(self, user_id: str) -> str | None:
        user = self.db.query(User).filter(User.id == user_id).first()
        if not user:
            return None
        if user.profile and user.profile.display_name:
            return user.profile.display_name.strip()
        if user.email:
            return user.email.split("@")[0].strip()
        return None

    def _identity_memory_text(self, user_id: str) -> str:
        recent_memories = self.memory_retriever.get_recent_memories(user_id, limit=100)
        identity_lines = []
        for memory in recent_memories:
            content = memory.content
            if re.search(r"\b(User name is|User is CEASER founder|User is .*founder)\b", content, flags=re.I):
                identity_lines.append(content)
        return " ".join(identity_lines)

    def _extract_memory_value(self, text: str, pattern: str) -> str | None:
        match = re.search(pattern, text, flags=re.I)
        return match.group(1).strip() if match else None

    def _calendar_target_date(self, message: str) -> date:
        normalized = message.lower()
        today = date.today()
        if "tomorrow" in normalized:
            return today + timedelta(days=1)
        if "today" in normalized:
            return today

        months = {
            "january": 1, "jan": 1,
            "february": 2, "feb": 2,
            "march": 3, "mar": 3,
            "april": 4, "apr": 4,
            "may": 5,
            "june": 6, "jun": 6,
            "july": 7, "jul": 7,
            "august": 8, "aug": 8,
            "september": 9, "sep": 9, "sept": 9,
            "october": 10, "oct": 10,
            "november": 11, "nov": 11,
            "december": 12, "dec": 12,
        }
        match = re.search(r"\b(january|jan|february|feb|march|mar|april|apr|may|june|jun|july|jul|august|aug|september|sept|sep|october|oct|november|nov|december|dec)\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?\b", normalized)
        if match:
            year = int(match.group(3) or today.year)
            return date(year, months[match.group(1)], int(match.group(2)))

        numeric = re.search(r"\b(\d{1,2})[/-](\d{1,2})(?:[/-](\d{2,4}))?\b", normalized)
        if numeric:
            day = int(numeric.group(1))
            month = int(numeric.group(2))
            year = int(numeric.group(3) or today.year)
            if year < 100:
                year += 2000
            return date(year, month, day)
        return today

    def _filter_calendar_events(self, events: list[dict], target_date: date) -> list[dict]:
        matched = []
        for event in events:
            event_date = self._calendar_event_date(event.get("start"))
            if event_date == target_date:
                matched.append(event)
        return matched

    def _calendar_event_date(self, value: str | None) -> date | None:
        if not value:
            return None
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).date()
        except ValueError:
            try:
                return date.fromisoformat(value[:10])
            except ValueError:
                return None

    def _format_calendar_date(self, value: date | None) -> str:
        if value is None:
            return "Date unavailable"
        return f"{value.strftime('%A, %B')} {value.day}, {value.year}"

    def _is_date_only_calendar_value(self, value: str | None) -> bool:
        return bool(value and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value))

    def _format_calendar_time(self, value: str | None) -> str:
        if not value:
            return "All day"
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return parsed.strftime("%I:%M %p").lstrip("0")
        except ValueError:
            return "All day"

    def _attached_documents(
        self,
        user_id: str,
        file_ids: list[str],
        *,
        include_content: bool = True,
        trace: dict[str, Any] | None = None,
    ) -> list[dict]:
        documents = []
        file_lookup_started = perf_counter()
        permission_started = perf_counter()
        for file_id in file_ids[:3]:
            file = self.files.get(file_id)
            if not file or file.user_id != user_id:
                continue
            document_payload = {
                "id": file.id,
                "name": file.name,
                "file_type": file.file_type,
                "metadata": file.extraction_metadata,
            }
            if include_content:
                document_payload["content"] = file.extracted_content[:4000]
            documents.append(document_payload)
        if trace is not None:
            trace["file_lookup_ms"] = round((perf_counter() - file_lookup_started) * 1000, 2)
            trace["permission_check_ms"] = round((perf_counter() - permission_started) * 1000, 2)
        return documents

    def _looks_like_file_summary_request(self, message: str, attached_documents: list[dict]) -> bool:
        if not attached_documents:
            return False
        normalized = message.lower()
        terms = (
            "summarize the uploaded document",
            "summarize the uploaded file",
            "summarize this document",
            "summarize this file",
            "summarize the document",
            "summarize the file",
            "uploaded document",
            "uploaded file",
            "this pdf",
            "this document",
        )
        return any(term in normalized for term in terms)

    def _get_conversation(self, conversation_id: str | None, *, user_id: str | None = None) -> Conversation | None:
        if not conversation_id:
            return None
        if user_id is not None:
            conversation = self.db.query(Conversation).filter(
                Conversation.id == conversation_id, Conversation.user_id == user_id,
            ).first()
            if conversation is None:
                logger.error("Conversation not found for id %s and user %s", conversation_id, user_id)
                raise ValueError("Conversation not found.")
            return conversation
        return self.conversations.get(conversation_id)

    def interrupt_stream_response(self, prepared: dict[str, Any], content: str) -> None:
        """Persist the last visible prefix without duplicating an already-created turn."""
        conversation_id = prepared.get("conversation_id")
        if not conversation_id or prepared.get("mode") != "generate":
            return
        message_id = prepared.get("assistant_message_id")
        message = self.db.get(Message, message_id) if message_id else None
        if message is None:
            message = self.begin_stream_response(prepared)
        if message is not None:
            # Never replace a longer durable prefix after interrupted worker work.
            if len(content) > len(message.content or ""):
                message.content = content
            message.extra_metadata = {
                **(message.extra_metadata or {}), "streaming": False, "status": "interrupted",
            }
            self.db.commit()

    def _conversation_context(self, conversation: Conversation | None) -> dict:
        if not conversation:
            return {
                "messages": [],
                "previous_research": None,
                "inferred_topic": None,
                "summary": None,
                "history_message_count": 0,
                "history_token_count": 0,
                "latest_user_message": None,
                "latest_assistant_message": None,
                "active_topic": None,
                "active_subtopic": None,
                "last_user_intent": None,
                "message_ids": [],
                "named_entities": [],
                "persisted_state": {},
            }

        # Read only a compact slice of history so follow-up continuity stays
        # available without dragging the full conversation through every turn.
        messages = self.conversations.list_recent_messages(conversation_id=conversation.id, limit=8)
        persisted_state = TaskStateSchema.normalize(conversation.conversation_state or {})
        recent_messages = messages[-8:]
        generation_messages = messages[-4:]
        older_messages = messages[:-4]
        compact_messages = []
        previous_research = None
        latest_user_message = None
        latest_assistant_message = None
        for item in reversed(recent_messages):
            metadata = item.extra_metadata
            research = metadata.get("research") if isinstance(metadata, dict) else None
            if research and not previous_research:
                previous_research = {
                    "query": research.get("query"),
                    "summary": research.get("summary"),
                    "sources": [
                        {
                            "title": source.get("title"),
                            "url": source.get("url"),
                            "snippet": source.get("snippet"),
                        }
                        for source in (research.get("sources") or [])[:6]
                    ],
                }
        for item in recent_messages:
            metadata = item.extra_metadata
            research = metadata.get("research") if isinstance(metadata, dict) else None
            # This list is chronological.  Keep overwriting so the context holds
            # the actual most recent turn rather than the oldest retained turn.
            if item.role == "assistant":
                # Continuations need the *end* of the previous response most:
                # it is where a long streamed answer may have stopped.
                latest_assistant_message = {"id": item.id, "content": item.content[-2400:]}
            if item.role == "user":
                latest_user_message = {"id": item.id, "content": item.content[:1200]}
            compact_messages.append(
                {
                    "id": item.id,
                    "role": item.role,
                    "content": item.content[:1600],
                    "research_query": research.get("query") if research else None,
                }
            )
        topic_history_messages = [{"role": item.role, "content": item.content[:1600]} for item in messages]
        history_messages = [{"role": item.role, "content": item.content[:1600]} for item in generation_messages]
        named_entities = list(dict.fromkeys([*self._extract_entities(compact_messages), *(persisted_state.get("important_entities") or [])]))[:8]
        active_topic = self._active_topic_from_messages(topic_history_messages) or persisted_state.get("active_topic")
        active_subtopic = self._active_subtopic_from_messages(topic_history_messages, active_topic) or persisted_state.get("active_subtopic")
        return {
            # The response pipeline receives only recent turns plus the compact
            # summary above. Topic resolution still considers the full history.
            "messages": history_messages,
            "previous_research": previous_research,
            "inferred_topic": self._infer_topic(compact_messages),
            "summary": conversation.conversation_summary or self._summarize_messages(older_messages),
            "history_message_count": len(messages),
            "history_token_count": max(1, round(sum(len(item.get("content", "")) for item in history_messages) / 4)),
            "latest_user_message": latest_user_message,
            "latest_assistant_message": latest_assistant_message,
            "active_topic": active_topic,
            "active_subtopic": active_subtopic,
            "last_user_intent": self._last_user_intent_from_messages(history_messages, active_topic),
            "message_ids": [item.id for item in messages],
            "named_entities": named_entities,
            "persisted_state": persisted_state,
        }

    @staticmethod
    def _lightweight_follow_up_context(follow_up_trace: dict) -> dict:
        """Avoid intent, memory, and document retrieval for ordinary continuations."""
        return {
            "intent": "conversation_follow_up",
            "output_format": "chat",
            "evidence": "",
            "source_count": 0,
            "retrieval_scope": "conversation_only",
            "retrieval_sources": ["compact_follow_up_context"],
            "intent_domain": None,
            "intent_subdomain": follow_up_trace.get("active_subtopic"),
            "_intent_ms": 0,
            "_retrieval_ms": 0,
            "_context_total_ms": 0,
            "_context_tokens": 0,
            "document_metadata_load_ms": 0,
            "file_lookup_ms": 0,
            "chunk_load_ms": 0,
            "vector_search_ms": 0,
            "keyword_search_ms": 0,
            "rerank_ms": 0,
            "context_build_ms": 0,
            "prompt_tokens": 0,
            "selected_chunks": 0,
            "cache_hit": True,
        }

    @staticmethod
    def _minimal_chat_context() -> dict:
        """Normal questions should not pay for retrieval that they do not need."""
        return {
            "intent": "general_chat",
            "output_format": "chat",
            "evidence": "",
            "source_count": 0,
            "retrieval_scope": "none",
            "retrieval_sources": ["minimal_chat_context"],
            "intent_domain": None,
            "intent_subdomain": None,
            "_intent_ms": 0,
            "_retrieval_ms": 0,
            "_context_total_ms": 0,
            "_context_tokens": 0,
            "document_metadata_load_ms": 0,
            "file_lookup_ms": 0,
            "chunk_load_ms": 0,
            "vector_search_ms": 0,
            "keyword_search_ms": 0,
            "rerank_ms": 0,
            "context_build_ms": 0,
            "prompt_tokens": 0,
            "selected_chunks": 0,
            "cache_hit": True,
        }

    @staticmethod
    def _can_use_minimal_chat_context(*, message: str, attached_documents: list[dict], file_ids: list[str], research_result: Any) -> bool:
        if attached_documents or file_ids or research_result:
            return False
        normalized = message.lower()
        memory_terms = ("remember", "memory", "my preference", "about me", "what do you know about me", "saved information")
        document_terms = ("document", "pdf", "file", "attachment", "uploaded", "knowledge base")
        return not any(term in normalized for term in memory_terms + document_terms)

    @staticmethod
    def _follow_up_generation_context(conversation_context: dict, follow_up_trace: dict) -> list[dict]:
        """Give the model only the last relevant exchange for a continuation."""
        previous_user = str(follow_up_trace.get("previous_user_message") or "").strip()
        previous_assistant = str(follow_up_trace.get("previous_assistant_excerpt") or "").strip()
        compact: list[dict] = []
        if previous_user:
            compact.append({"role": "user", "content": previous_user[:1200]})
        if previous_assistant:
            compact.append({"role": "assistant", "content": previous_assistant[-2400:]})
        return compact or list(conversation_context.get("messages") or [])[-2:]

    def _maybe_research(self, query: str, selected_agent_names: list[str]):
        return self.research_engine.research(
            query,
            include_images=self._should_include_research_images(query, selected_agent_names),
        )

    def _execute_research(
        self,
        user_id: str,
        message: str,
        conversation_id: str | None,
        conversation_context: dict | None,
        query: str,
        selected_agent_names: list[str],
        should_run_research: bool,
    ):
        """Execute research using LangGraph Alex if enabled, otherwise use existing engine.

        Phase 3: Conditional integration of LangGraph research agent.
        Falls back to existing ResearchEngine if Alex fails or flag is disabled.
        """
        if not should_run_research:
            return None

        if not settings.enable_langgraph_research:
            # Current path: existing research engine
            return self._maybe_research(query, selected_agent_names)

        # Phase 3: LangGraph Alex path with fallback
        try:
            from app.agents.langgraph.context_adapter import ContextAdapter
            from app.agents.langgraph.factory import create_research_agent

            # Build context from existing CEASER services
            context_adapter = ContextAdapter(db=self.db)
            research_context = context_adapter.build_research_context(
                user_id=user_id,
                query=query,
                conversation_id=conversation_id,
                message_limit=10,
                memory_limit=5,
            )

            # Create and invoke LangGraph Alex
            agent = create_research_agent(
                db=self.db,
                user_id=user_id,
                initial_context=research_context,
            )
            result = agent.invoke(query)

            # Convert LangGraph result to ResearchResult format
            # The result contains: user_goal, messages, research_result, final_response
            if result and result.get("research_result"):
                research_data = result["research_result"]
                from app.engines.research_engine.engine import ResearchResult

                return ResearchResult(
                    query=result.get("user_goal", query),
                    summary=result.get("final_response", ""),
                    sources=research_data.get("sources", []),
                    key_findings=research_data.get("key_findings", []),
                    citations=research_data.get("citations", []),
                    images=research_data.get("images", []),
                    timings=research_data.get("timings", {}),
                )
            return None
        except Exception as e:
            # Fallback: log safely and use existing research engine
            logger.warning(
                "LangGraph research failed, falling back to ResearchEngine",
                extra={"error_type": type(e).__name__, "user_id": user_id},
            )
            try:
                return self._maybe_research(query, selected_agent_names)
            except Exception as fallback_error:
                logger.error(
                    "Fallback research also failed",
                    extra={"error_type": type(fallback_error).__name__, "user_id": user_id},
                )
                return None

    @staticmethod
    def _generate_image_response(
        self,
        *,
        user_id: str,
        message: str,
        conversation_id: str | None,
        request_id: str | None,
        parent_message_id: str | None,
        image_model_preference: str | None,
    ) -> dict:
        provider = HuggingFaceImageGenerationProvider(self.db)
        service = ImageGenerationService(provider=provider)
        request = ImageGenerationRequest(
            prompt=message,
            model_id=image_model_preference or None,
            size="1024x1024",
            count=1,
        )
        result = service.generate(user_id, request)[0]
        if result.status != "completed" or not result.asset_id:
            response = "CEASER could not generate the image right now. Please try again."
            return self._direct_response(
                user_id=user_id,
                conversation=self._get_conversation(conversation_id),
                conversation_id=conversation_id,
                conversation_context={"messages": [{"content": message}]},
                follow_up_trace={"follow_up_detected": False, "active_topic": None, "resolved_entities": [], "context_source": []},
                response=response,
                selected_agents=["Nova"],
                workflow_type="image_generation",
                summary="Image generation failed.",
                request_id=request_id,
                parent_message_id=parent_message_id,
            )
        generated_image = {
            "asset_id": result.asset_id,
            "filename": f"ceaser-image-{result.asset_id}.png",
            "mime_type": result.mime_type or "image/png",
            "size": 0,
            "reference": result.reference or "",
            "origin": "generated",
            "caption": f"Generated using {result.model_id or settings.huggingface_image_model}",
            "alt_text": message[:160],
            "title": "Generated image",
        }
        return self._direct_response(
            user_id=user_id,
            conversation=self._get_conversation(conversation_id),
            conversation_id=conversation_id,
            conversation_context={"messages": [{"content": message}]},
            follow_up_trace={"follow_up_detected": False, "active_topic": None, "resolved_entities": [], "context_source": []},
            response=f"Generated an image with {result.model_id or settings.huggingface_image_model}.",
            selected_agents=["Nova"],
            workflow_type="image_generation",
            summary="Image generation completed.",
            request_id=request_id,
            parent_message_id=parent_message_id,
            response_metadata={"generated_image": generated_image},
        )

    @staticmethod
    def _should_include_research_images(message: str, selected_agents: list[str]) -> bool:
        """Use image search only when pictures materially improve the answer."""
        normalized = message.lower()
        agents = {str(agent).lower() for agent in selected_agents}
        if "bolt" in agents:
            return False
        non_visual_tasks = (
            "code", "script", "function", "component", "html", "css", "javascript",
            "python", "sql", "debug", "fix error", "write an email", "rewrite",
            "translate", "summarize", "summary", "study plan", "checklist",
        )
        if any(term in normalized for term in non_visual_tasks):
            return False
        explicit_visual = (
            "show images", "show photos", "show pictures", "images of", "photos of",
            "pictures of", "what does it look like", "visual examples", "image gallery",
        )
        if any(term in normalized for term in explicit_visual):
            return True
        visual_subjects = (
            "places to visit", "tourist places", "travel destinations", "monuments",
            "architecture", "buildings", "weapons", "war machines", "aircraft",
            "cars", "vehicles", "fashion", "artwork", "paintings", "wildlife",
            "animals", "food dishes", "products", "phones", "laptops",
        )
        return any(term in normalized for term in visual_subjects)

    @staticmethod
    def _is_image_generation_request(message: str) -> bool:
        """Recognize explicit creation requests without treating ordinary visual queries as generation."""
        normalized = " ".join(str(message or "").lower().split())
        creation_intent = re.search(r"\b(?:create|generate|make|design|draw|illustrate)\b", normalized)
        image_subject = re.search(
            r"\b(?:image|picture|photo|illustration|artwork|poster|wallpaper|logo|thumbnail)\b",
            normalized,
        )
        return bool(creation_intent and image_subject)

    def _should_run_heavy_pipeline(self, message: str) -> bool:
        return self._is_explicit_workflow_creation_request(message)

    def _is_explicit_workflow_creation_request(self, message: str) -> bool:
        """Route explicit deliverable requests through the artifact workflow.

        Ordinary questions remain chat turns. A request only becomes a workflow
        when it contains both a creation intent and a concrete deliverable, so
        asking about documents or presentations cannot create files by accident.
        """
        normalized = " ".join(message.lower().split())
        if re.search(r"\b(how (?:do|can|should) (?:i|we)|how to|explain|what is|why)\b", normalized):
            return False
        creation_intent = re.search(
            r"\b(create|make|build|generate|prepare|produce|write|draft|turn|convert)\b",
            normalized,
        )
        deliverable = re.search(
            r"\b(presentation|slides?|slide deck|pitch deck|pptx|document|docx|pdf|"
            r"report|revision sheet|study notes?|spreadsheet|workbook|excel|xlsx|"
            r"business plan|research report|study plan|resume|interview kit|demo plan|idea board)\b",
            normalized,
        )
        return bool(creation_intent and deliverable)

    def _should_run_research(self, message: str, selected_agents: list[str]) -> bool:
        normalized = message.lower()
        explicit_research = any(
            term in normalized
            for term in [
                "research", "latest", "news", "sources", "citations", "web", "internet", "online", "competitor", "market",
                "current", "currently", "today", "recent", "as of", "this week", "this month", "this year", "live update",
                "stats", "statistics", "centuries", "career stats", "records",
            ]
        )
        _ = selected_agents
        asks_for_recent_year = bool(re.search(r"\b20(?:2[5-9]|[3-9]\d)\b", normalized))
        return explicit_research or asks_for_recent_year

    @staticmethod
    def _should_run_live_research(*, route: KnowledgeRoute, has_internal_context: bool) -> bool:
        """Search only freshness/external routes after user-scoped evidence misses."""
        if has_internal_context:
            return False
        return route is KnowledgeRoute.RESEARCH

    @staticmethod
    def _should_use_dataset(message: str, route: KnowledgeRoute) -> bool:
        """Dataset evidence is opt-in, never generic chat overhead."""
        if route not in {KnowledgeRoute.GENERAL, KnowledgeRoute.RESEARCH, KnowledgeRoute.FILE}:
            return False
        return bool(
            re.search(
                r"\b(?:dataset|training data|benchmark data|hugging\s*face dataset|data corpus)\b",
                message,
                re.IGNORECASE,
            )
        )

    @staticmethod
    def _has_relevant_internal_context(
        *,
        message: str,
        knowledge_context: dict[str, Any] | None,
        memories: list[dict] | None,
    ) -> bool:
        """Only block live search when CEASER has usable user-scoped evidence."""
        context = knowledge_context or {}
        evidence = str(context.get("evidence") or "").strip()
        if evidence:
            return True

        query_terms = CeaserOrchestrator._meaningful_terms(message)
        if not query_terms:
            return False

        for memory in memories or []:
            memory_text = " ".join(
                str(memory.get(key) or "")
                for key in ("title", "name", "summary", "content", "text", "description")
            )
            memory_terms = CeaserOrchestrator._meaningful_terms(memory_text)
            if len(query_terms & memory_terms) >= 2:
                return True
        return False

    @staticmethod
    def _meaningful_terms(text: str) -> set[str]:
        stopwords = {
            "about", "after", "again", "also", "and", "answer", "are", "can", "could", "current",
            "did", "does", "explain", "for", "from", "give", "have", "how", "into", "latest",
            "make", "more", "please", "recent", "search", "show", "summarize", "tell", "that",
            "the", "their", "them", "then", "there", "this", "today", "what", "when", "where",
            "which", "with", "would", "you", "your",
        }
        return {
            token
            for token in re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_-]{2,}", text.lower())
            if token not in stopwords
        }

    def _default_stream_agents(self, message: str) -> list[str]:
        if not settings.agents_enabled:
            return []
        selection = self.specialist_agents.select(message)
        if selection.route != "SPECIALIST":
            return []
        return [self.specialist_agents.registry.get(agent_id).name for agent_id in selection.agent_ids if self.specialist_agents.registry.get(agent_id)]

    @staticmethod
    def _is_report_request(message: str) -> bool:
        normalized = message.lower()
        return bool(re.search(r"\b(?:report|project plan|implementation plan|system design)\b", normalized))

    @staticmethod
    def _requires_rich_context(message: str) -> bool:
        """Keep only genuinely contextual requests on the retrieval path."""
        normalized = message.lower()
        return any(
            term in normalized
            for term in ("startup", "business", "strategy", "project plan", "report", "workflow", "market", "competitor")
        )

    def _research_query(self, message: str, conversation_context: dict | None = None) -> str:
        normalized = message.strip()
        previous_research = (conversation_context or {}).get("previous_research") or {}
        previous_query = (previous_research.get("query") or "").strip()
        inferred_topic = ((conversation_context or {}).get("inferred_topic") or "").strip()
        carryover_topic = previous_query or inferred_topic
        if carryover_topic and self._is_follow_up_research_request(normalized):
            return self._follow_up_research_query(normalized, carryover_topic)

        quoted = re.findall(r'"([^"]+)"|' + r"'([^']+)'", normalized)
        quoted_terms = [first or second for first, second in quoted if first or second]
        if quoted_terms:
            return quoted_terms[0].strip()

        if self._is_current_statistics_request(normalized):
            return self._current_statistics_query(normalized)

        latest_release = re.search(
            r"\b(?:latest|newest|most recent|new)\s+release\s+of\s+(?:the\s+)?(.+?)[?.!]*$",
            normalized,
            flags=re.I,
        )
        if latest_release:
            subject = self._clean_research_query(latest_release.group(1))
            return f"{subject} latest release official" if subject else normalized

        corporate_event = re.search(
            r"\b(.+?)\s+(?:acquisition|aquisition|acquired|acquire|buyout|merger|merged)\s+(?:of|with)?\s*(.+?)[?.!]*$",
            normalized,
            flags=re.I,
        )
        if corporate_event:
            buyer = re.sub(r"^(?:do you know anything about|what do you know about|tell me about)\s+", "", corporate_event.group(1), flags=re.I).strip()
            target = corporate_event.group(2).strip()
            return f"{buyer} acquisition of {target} latest official"

        emerging_model = re.search(
            r"\b(?:gpt|got|gemini|claude|llama|grok|nemotron)\s*-?\s*\d+(?:\.\d+)?(?:\s+[A-Za-z][A-Za-z0-9_-]+)?",
            normalized,
            flags=re.I,
        )
        if emerging_model:
            query = emerging_model.group(0).strip()
            return re.sub(r"^got(?=\s*-?\s*\d)", "GPT", query, flags=re.I)

        topic_patterns = [
            r"\bresearch\s+(?:on|about)?\s*(.+?)(?:\s+and\s+(?:give|show|share|list)|\s+then\s+(?:give|show|share|list)|$)",
            r"\bdo\s+(?:some\s+)?research\s+(?:on|about)?\s*(.+?)(?:\s+and\s+(?:give|show|share|list)|\s+then\s+(?:give|show|share|list)|$)",
            r"\bsearch\s+(?:the\s+web\s+)?(?:for|about)?\s*(.+?)(?:\s+and\s+(?:give|show|share|list)|\s+then\s+(?:give|show|share|list)|$)",
            r"\blook\s+up\s+(.+?)(?:\s+and\s+(?:give|show|share|list)|\s+then\s+(?:give|show|share|list)|$)",
            r"\bcheck\s+(.+?)\s+(?:on|in|using)\s+(?:the\s+)?(?:web|internet|online)\b",
        ]
        for pattern in topic_patterns:
            match = re.search(pattern, normalized, flags=re.I)
            if match:
                cleaned = self._clean_research_query(match.group(1))
                if cleaned:
                    return cleaned

        if re.search(r"\b(?:latest|current|today|recent|this week|this month|this year|news|up to date)\b", normalized, flags=re.I):
            current_query = re.sub(
                r"^(?:what|who|when|where|why|how)\s+(?:do|does|did|is|are|was|were|can)\s+"
                r"(?:you\s+)?(?:know\s+)?(?:anything\s+)?(?:about\s+)?",
                "",
                normalized,
                flags=re.I,
            )
            current_query = re.sub(r"^(?:tell|show|give)\s+me\s+(?:about\s+)?", "", current_query, flags=re.I)
            cleaned = self._clean_research_query(current_query)
            if cleaned:
                return cleaned

        name_match = re.search(r"\b(?:name|called)\s+([A-Z][A-Za-z0-9_-]{2,})\b", normalized)
        if name_match:
            return name_match.group(1)

        proper_names = re.findall(r"\b[A-Z][A-Za-z0-9_-]{4,}\b", normalized)
        blocked = {"CEASER", "Nova", "Atlas", "Zeus", "Alex", "Friday", "Bolt"}
        proper_names = [name for name in proper_names if name not in blocked]
        if proper_names:
            return proper_names[0]

        cleaned = re.sub(r"\b(do|some|research|on|about|and|then|give|me|the|resources|you|did|search|web|using|name|check|please)\b", " ", normalized, flags=re.I)
        cleaned = self._clean_research_query(cleaned)
        return cleaned or normalized

    def _clean_research_query(self, value: str) -> str:
        cleaned = re.sub(r"\b(a|an|the|and|then|me|please|resources|sources|links|citations|you|did|found|for|this|topic)\b", " ", value, flags=re.I)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" .?,")
        return cleaned

    def _is_current_statistics_request(self, message: str) -> bool:
        normalized = message.lower()
        has_freshness = any(term in normalized for term in ["current", "latest", "as of", "today", "updated", "recent"])
        has_stats = any(term in normalized for term in ["stats", "statistics", "centuries", "runs", "records", "career"])
        return has_freshness and has_stats

    def _current_statistics_query(self, message: str) -> str:
        cleaned = self._clean_research_query(message)
        if not re.search(r"\b(?:2026|latest|current|updated)\b", cleaned, flags=re.I):
            cleaned = f"{cleaned} latest 2026"
        if not re.search(r"\b(?:official|espncricinfo|icc|stats)\b", cleaned, flags=re.I):
            cleaned = f"{cleaned} official stats"
        return cleaned

    def _is_follow_up_research_request(self, message: str) -> bool:
        normalized = message.lower()
        follow_up_terms = [
            "top",
            "list",
            "these",
            "those",
            "them",
            "from that",
            "from this",
            "just give",
            "give me",
            "make a list",
        ]
        has_follow_up = any(term in normalized for term in follow_up_terms)
        has_new_topic = any(term in normalized for term in ["healthtech", "healthcare", "digital health", "medtech", "biotech", "2026", "2025"])
        return has_follow_up and not has_new_topic

    def _follow_up_research_query(self, message: str, previous_query: str) -> str:
        count_match = re.search(r"\btop\s+(\d+)\b", message, flags=re.I)
        count = count_match.group(1) if count_match else ""
        prefix = f"top {count} " if count else ""
        if "startups" in previous_query.lower() or "startup" in previous_query.lower():
            return f"{prefix}{previous_query}".strip()
        if any(term in message.lower() for term in ("knowledge cutoff", "till which year", "up to date")):
            return f"{previous_query} latest verified information 2026"
        cleaned = self._clean_research_query(message)
        return f"{prefix}{previous_query} {cleaned}".strip()

    @staticmethod
    def _previous_artifacts(conversation_context: dict) -> list[dict]:
        """Extract artifacts from conversation messages for response planning."""
        artifacts = []
        for msg in reversed(conversation_context.get("messages", [])):
            if msg.get("role") != "assistant":
                continue
            content = msg.get("content", "")
            if "```" in content:
                artifact_type = "code"
                if "```html" in content or "```javascript" in content:
                    artifact_type = "code"
                elif "# " in content or "## " in content:
                    artifact_type = "document"
                artifacts.append({
                    "id": f"artifact_{len(artifacts)}",
                    "type": artifact_type,
                    "format": "markdown",
                    "content": content[:2000],
                })
        return artifacts

    @staticmethod
    def _response_plan_payload(plan) -> dict:
        """Convert ResponsePlan to a serializable payload for the context."""
        if plan is None:
            return {}
        from dataclasses import asdict
        return asdict(plan) if hasattr(plan, "__dataclass_fields__") else {
            "operation": str(plan.operation) if plan.operation else None,
            "reference": plan.reference,
            "target_artifact_id": plan.target_artifact_id,
            "preserve_format": plan.preserve_format,
            "output_mode": plan.output_mode,
            "change_type": plan.change_type,
            "constraints": plan.constraints,
            "confidence": plan.confidence,
        }

    @staticmethod
    def _non_generative_operation(plan_payload: dict) -> bool:
        """Check if the operation should not generate new code."""
        operation = plan_payload.get("operation", "")
        return operation in {"EXPLAIN", "SUMMARIZE", "CLARIFY", "VERIFY"}

    def _contextualize_follow_up(self, message: str, follow_up_trace: dict, response_plan: dict | None = None) -> str:
        """Build contextualized follow-up message with response plan guidance."""
        if not follow_up_trace.get("follow_up_detected"):
            return message
        operation = response_plan.get("operation") if response_plan else None
        if operation in {"EXPLAIN", "SUMMARIZE", "CLARIFY"}:
            if not (follow_up_trace.get("active_topic") or "").strip():
                return message
            topic = (follow_up_trace.get("active_topic") or "").strip()
            subtopic = (follow_up_trace.get("active_subtopic") or "").strip()
            focus = f" Focus on the {subtopic}." if subtopic else ""
            return (
                f"System instruction: Explain the active topic in {response_plan.get('constraints', {}).get('complexity', 'clear')} language without regenerating the entire artifact.{focus}\n"
                f"Active topic: {topic}\n"
                f"Current user message: {message}"
            )
        topic = (follow_up_trace.get("active_topic") or "").strip()
        if not topic:
            return message
        previous_user = (follow_up_trace.get("previous_user_message") or "").strip()
        previous_assistant = (follow_up_trace.get("previous_assistant_excerpt") or "").strip()
        summary = (follow_up_trace.get("conversation_summary") or "").strip()
        entities = ", ".join(follow_up_trace.get("resolved_entities") or [])
        intent = follow_up_trace.get("follow_up_intent") or "expand"
        subtopic = (follow_up_trace.get("active_subtopic") or "").strip()
        instruction_by_intent = {
            "continue": "Continue from the last useful point. Do not repeat the answer already given.",
            "simplify": "Explain the active topic in simpler language while keeping the topic unchanged.",
            "summarize": "Give a concise summary of the active topic and the prior answer.",
            "examples": "Give concrete examples that clarify the active topic.",
            "history": "Answer the history aspect of the active topic.",
            "why_how": "Answer the user's why/how question about the active topic.",
            "subtopic": "Treat this as a subtopic of the active topic. Keep the main topic and focus on this specific part.",
            "expand": "Expand the prior answer with new, useful detail; do not define the wording of the follow-up in isolation.",
        }
        return "\n\n".join(
            [
                "System instruction: Resolve the current request using the active conversation topic. Do not treat vague words such as 'depth', 'detail', 'more', 'continue', 'it', or 'this' as independent topics. Do not describe CEASER unless explicitly asked.",
                f"Active topic: {topic}",
                f"Active subtopic: {subtopic or 'None'}",
                f"Follow-up intent: {intent}",
                instruction_by_intent.get(intent, instruction_by_intent["expand"]),
                f"Resolved entities: {entities or topic}",
                f"Previous user message: {previous_user or 'None'}",
                f"Previous assistant answer: {previous_assistant or 'None'}",
                f"Older conversation summary: {summary or 'None'}",
                f"Current user message: {message}",
            ]
        )

    def _follow_up_trace(self, *, message: str, conversation_context: dict, parent_message_id: str | None) -> dict:
        previous_research = conversation_context.get("previous_research") or {}
        latest_assistant_message = conversation_context.get("latest_assistant_message") or {}
        latest_user_message = conversation_context.get("latest_user_message") or {}
        latest_assistant_content = latest_assistant_message.get("content", "") if isinstance(latest_assistant_message, dict) else ""
        latest_user_content = latest_user_message.get("content", "") if isinstance(latest_user_message, dict) else ""
        prior_topic = (
            conversation_context.get("active_topic")
            or previous_research.get("query")
            or conversation_context.get("inferred_topic")
            or self._topic_from_previous_assistant(latest_assistant_content)
            or self._topic_from_previous_user(latest_user_content)
        )
        prior_subtopic = conversation_context.get("active_subtopic")
        resolution = self._resolve_conversation_turn(message, prior_topic, prior_subtopic)
        active_topic = resolution.get("active_topic") or prior_topic
        active_subtopic = resolution.get("active_subtopic") or prior_subtopic
        # A clearly introduced subject becomes the new active topic.  A vague
        # request stays attached to the existing one.
        if resolution.get("new_topic"):
            active_topic = resolution.get("explicit_topic") or active_topic
            active_subtopic = None
        if not active_topic:
            active_topic = (
            previous_research.get("query")
            or conversation_context.get("inferred_topic")
            or self._topic_from_previous_assistant(latest_assistant_content)
            or self._topic_from_previous_user(latest_user_content)
            )
        # Conversation continuity must not depend on a heuristic successfully
        # naming the topic. A prior assistant/user exchange is sufficient for
        # vague follow-ups such as "explain more" or "what about that".
        prior_exchange_available = bool(
            latest_user_content
            or latest_assistant_content
            or conversation_context.get("summary")
            or conversation_context.get("persisted_state")
        )
        follow_up_detected = bool(resolution.get("follow_up_detected") and prior_exchange_available)
        resolved_entities = list(conversation_context.get("named_entities") or [])
        if active_topic and active_topic not in resolved_entities:
            resolved_entities.insert(0, active_topic)
        context_source = []
        if latest_user_content:
            context_source.append("previous_user_message")
        if latest_assistant_content:
            context_source.append("previous_assistant_answer")
        if conversation_context.get("summary"):
            context_source.append("conversation_summary")
        if parent_message_id:
            context_source.append("parent_message_id")
        return {
            "follow_up_detected": follow_up_detected,
            "follow_up_intent": resolution.get("intent"),
            "active_topic": active_topic,
            "active_subtopic": active_subtopic,
            "resolved_entities": resolved_entities[:6],
            "context_source": context_source,
            "previous_user_message": latest_user_content,
            "previous_assistant_excerpt": latest_assistant_content,
            "conversation_summary": conversation_context.get("summary"),
        }

    def _is_conversation_follow_up(self, message: str) -> bool:
        return bool(self._resolve_conversation_turn(message, None).get("follow_up_detected"))

    def _resolve_conversation_turn(self, message: str, prior_topic: str | None, prior_subtopic: str | None = None) -> dict:
        """Classify a turn before generating an answer.

        Short requests are deliberately resolved against the active topic.  This
        prevents phrases such as "explain in depth" from becoming a request to
        explain the word "depth".
        """
        # Casual acknowledgements often prefix a continuation ("fine explain
        # more"). Remove only those when the rest is clearly a follow-up, so
        # they cannot be mistaken for a new topic.
        turn_message = re.sub(
            r"^(?:fine|okay|ok|alright|sure|yes|yeah|yep)[,!\s]+(?=(?:explain|tell|give|go|continue|more|details|why|how)\b)",
            "",
            message.strip(),
            flags=re.I,
        )
        normalized = re.sub(r"\s+", " ", turn_message.lower()).strip(" .?!")
        explicit_subtopic = self._extract_subtopic_request(turn_message, prior_topic)
        explicit_topic = self._extract_explicit_topic(turn_message)
        follow_up_patterns = {
            "continue": r"^(continue|go on|keep going|carry on|what else)(?:\s+please)?$|\bcontinue (?:from|with)\b|\b(?:response|answer|generation|it)\s+(?:stopped|was cut off|cut off|ended)\b|\b(?:finish|complete)\s+(?:it|the response|the answer)\b",
            "simplify": r"\b(explain|say|put).{0,20}\b(simple|simpler|plain)\b|\bin simple words\b|\bbriefly\b|\bshort version\b",
            "summarize": r"\b(summarize|summary|recap|tl;dr)\b",
            "examples": r"\b(?:another|one more|more)?\s*(example|examples|illustrate|use case|use cases)\b",
            "history": r"\b(history|historical|origin|origins|background)\b",
            "why_how": r"^(why|how)(\s|$)|\b(why|how) (does|do|did|is|are|can|would)\b",
            "expand": r"\b(?:explain(?: me)?|tell me|give me|go) (?:more|further|deeper|depth|detail|in depth|in detail|in detail please)\b|\b(elaborate|more details|more information|everything about|add one more|do the same|finish it|change that|what did you mean)\b|^(more|details|depth|detail|in depth|in detail)$",
        }
        intent = next((name for name, pattern in follow_up_patterns.items() if re.search(pattern, normalized)), None)
        referential_follow_up = bool(
            prior_topic
            and (
                intent
                or re.search(
                    r"\b(?:another|one more|first one|second one|previous one|which one|same for|study tomorrow|do tomorrow|what should i)\b",
                    normalized,
                )
            )
        )
        if referential_follow_up:
            explicit_topic = None
        # A request to resume a cut-off answer is a continuation even though
        # the generic topic extractor can turn its wording into a faux topic.
        if intent == "continue":
            explicit_topic = None
        pronoun_reference = bool(re.search(r"\b(this|that|it|them|they|him|her|one|first one|second one|previous|the previous answer|above)\b", normalized))
        connector = bool(re.match(r"^(and|also|then|so)\b", normalized))
        is_short = len(normalized.split()) <= 7
        vague_follow_up = bool(intent or pronoun_reference or connector or referential_follow_up)

        if explicit_subtopic and prior_topic:
            return {
                "follow_up_detected": True,
                "new_topic": False,
                "explicit_topic": None,
                "active_topic": prior_topic,
                "active_subtopic": explicit_subtopic,
                "intent": "subtopic",
            }

        # A named subject is a new topic even if the wording also contains a
        # follow-up phrase (for example, "tell me more about Bahubali").  The
        # generic follow-up filter above has already removed phrases such as
        # "explain in depth" and "tell me more", which should stay attached
        # to the active topic.
        if explicit_topic:
            return {
                "follow_up_detected": False,
                "new_topic": True,
                "explicit_topic": explicit_topic,
                "active_topic": explicit_topic,
                "active_subtopic": None,
                "intent": "new_topic",
            }
        return {
            "follow_up_detected": vague_follow_up,
            "new_topic": False,
            "explicit_topic": None,
            "active_topic": prior_topic,
            "active_subtopic": prior_subtopic,
            "intent": intent or "expand",
        }

    def _extract_subtopic_request(self, message: str, prior_topic: str | None) -> str | None:
        if not prior_topic:
            return None
        normalized = re.sub(r"\s+", " ", message).strip(" .?!")
        history_match = re.search(r"\b(?:its|the)\s+(history|culture|geography|economy|tourism|architecture|food|education|transportation)\b", normalized, flags=re.I)
        if history_match:
            return history_match.group(1).title()
        about_match = re.fullmatch(r"(?:what|how) about (?:the )?(.+)", normalized, flags=re.I)
        if about_match:
            candidate = about_match.group(1).strip(" .?!")
            if candidate and len(candidate.split()) <= 8:
                return candidate.title()
        generic_subtopics = {
            "history", "culture", "tourism", "geography", "economy", "architecture",
            "food", "education", "transportation", "festivals", "rulers", "dynasty",
            "wodeyars", "wodeyar",
        }
        topic_match = re.fullmatch(
            r"(?:now\s+)?(?:explain|tell me about|describe)\s+(?:the\s+)?(.+)",
            normalized,
            flags=re.I,
        )
        if topic_match:
            candidate = topic_match.group(1).strip(" .?!").lower()
            if candidate in generic_subtopics:
                return candidate.title()
        return None

    def _extract_explicit_topic(self, message: str) -> str | None:
        value = re.sub(r"\s+", " ", message).strip(" .?!")
        if not value or self._is_generic_follow_up_phrase(value):
            return None
        value = re.sub(
            r"^(?:now\s+)?(?:can you\s+)?(?:please\s+)?(?:tell|explain|describe|teach|show|give|help me understand|what is|what are)\s+(?:me\s+)?(?:more\s+)?(?:about\s+)?",
            "",
            value,
            flags=re.I,
        )
        value = re.sub(r"^(?:about\s+)", "", value, flags=re.I)
        value = re.sub(r"\b(?:please|in detail|in depth|briefly|more|further)\b", " ", value, flags=re.I)
        value = re.sub(r"\s+", " ", value).strip(" .?!")
        if not value or self._is_generic_follow_up_phrase(value):
            return None
        return value[:160]

    def _is_generic_follow_up_phrase(self, value: str) -> bool:
        normalized = re.sub(r"\s+", " ", value.lower()).strip(" .?!")
        return bool(re.fullmatch(
            r"(?:explain(?: me)?(?: in)?|tell me|give me|go)?\s*(?:more|more details|more information|depth|detail|in depth|in detail|briefly|continue|go deeper|elaborate|examples?|why|how|what else|everything|this|that|it|them|they|the previous answer)",
            normalized,
        ))

    def _active_topic_from_messages(self, messages: list[dict]) -> str | None:
        """Replay user turns so topic changes and subtopics stay distinct."""
        active_topic = None
        active_subtopic = None
        for item in messages:
            if item.get("role") != "user":
                continue
            resolution = self._resolve_conversation_turn(item.get("content", ""), active_topic, active_subtopic)
            if resolution.get("new_topic"):
                active_topic = resolution.get("active_topic")
                active_subtopic = None
            elif resolution.get("active_topic"):
                active_topic = resolution.get("active_topic")
                active_subtopic = resolution.get("active_subtopic") or active_subtopic
        return active_topic

    def _active_subtopic_from_messages(self, messages: list[dict], topic: str | None) -> str | None:
        active_topic = None
        active_subtopic = None
        for item in messages:
            if item.get("role") != "user":
                continue
            resolution = self._resolve_conversation_turn(item.get("content", ""), active_topic, active_subtopic)
            if resolution.get("new_topic"):
                active_topic = resolution.get("active_topic")
                active_subtopic = None
            elif resolution.get("active_topic"):
                active_topic = resolution.get("active_topic")
                active_subtopic = resolution.get("active_subtopic") or active_subtopic
        return active_subtopic if active_topic == topic else None

    def _last_user_intent_from_messages(self, messages: list[dict], topic: str | None) -> str | None:
        subtopic = self._active_subtopic_from_messages(messages, topic)
        for item in reversed(messages):
            if item.get("role") == "user":
                return self._resolve_conversation_turn(item.get("content", ""), topic, subtopic).get("intent")
        return None

    def _summarize_messages(self, messages: list) -> str | None:
        if not messages:
            return None
        snippets: list[str] = []
        for item in messages[-8:]:
            content = item.content.strip()
            if not content:
                continue
            snippets.append(f"{item.role}: {content[:180]}")
        return " | ".join(snippets)[:900] if snippets else None

    def _persist_conversation_state(
        self,
        *,
        conversation: Conversation,
        message: str,
        response: str,
        follow_up_trace: dict,
        previous_state: dict,
    ) -> None:
        # --- Legacy field computation (unchanged behavior) ---
        active_topic = follow_up_trace.get("active_topic") or previous_state.get("active_topic")
        active_subtopic = follow_up_trace.get("active_subtopic") or previous_state.get("active_subtopic")
        entities = list(dict.fromkeys([
            *(follow_up_trace.get("resolved_entities") or []),
            *(previous_state.get("important_entities") or []),
        ]))[:8]
        normalized = message.lower()
        unfinished_goal = previous_state.get("unfinished_goal")
        if any(term in normalized for term in ("plan", "build", "create", "learn", "study")):
            unfinished_goal = message[:240]
        if any(term in normalized for term in ("done", "finished", "complete the plan", "cancel")):
            unfinished_goal = None

        # --- V1 state merge (deterministic, no network calls) ---
        # Normalize previous state to V1 structure first
        v1_state = TaskStateSchema.normalize(previous_state)

        # Extract explicit user-provided state from the current message.
        # This is purely local/deterministic (no LLM calls).
        try:
            v1_state = extract_user_state(message, v1_state)
        except Exception:
            # Never crash state persistence due to extraction failure
            pass

        # Merge updated legacy fields into V1 state
        v1_state = merge_state(v1_state, {
            "active_topic": active_topic,
            "active_subtopic": active_subtopic,
            "active_task": message[:240],
            "unfinished_goal": unfinished_goal,
            "important_entities": entities,
            "important_decisions": previous_state.get("important_decisions") or [],
            "last_relevant_turn": message[:240],
        })

        # --- Summary (unchanged behavior) ---
        summary_parts = [
            f"Topic: {active_topic}" if active_topic else None,
            f"Current task: {message[:240]}",
            f"Unfinished goal: {unfinished_goal}" if unfinished_goal else None,
            f"Entities: {', '.join(entities)}" if entities else None,
            f"Last response focus: {self._response_focus(response)}" if response else None,
        ]
        self.conversations.update_state(
            conversation,
            summary=" | ".join(part for part in summary_parts if part)[:1200],
            state=v1_state,
        )

    @staticmethod
    def _response_focus(response: str) -> str:
        plain = re.sub(r"[`*_#>\[\]]", " ", response)
        return re.sub(r"\s+", " ", plain).strip()[:280]

    def _extract_entities(self, messages: list[dict]) -> list[str]:
        combined = " ".join(item.get("content", "") for item in messages)
        title_case = re.findall(r"\b[A-Z][a-zA-Z]{2,}(?:\s+[A-Z][a-zA-Z]{2,})?\b", combined)
        ignored = {"Ceaser", "System", "Current", "User", "Assistant", "Important", "None"}
        entities: list[str] = []
        for item in title_case:
            cleaned = item.strip()
            if cleaned in ignored or cleaned in entities:
                continue
            entities.append(cleaned)
        return entities[:8]

    def _topic_from_previous_assistant(self, content: str) -> str | None:
        match = re.search(r"\*\*(.+?)\*\*", content)
        if match:
            return match.group(1).split(":")[0].strip()
        return None

    def _topic_from_previous_user(self, content: str) -> str | None:
        return self._extract_explicit_topic(content)

    def _infer_topic(self, messages: list[dict]) -> str | None:
        text = " ".join(item.get("content", "") for item in messages).lower()
        if "healthtech" in text and "startup" in text and "2026" in text:
            return "healthtech startups started in 2026"
        if "healthcare" in text and "startup" in text and "2026" in text:
            return "healthcare startups started in 2026"
        if "digital health" in text and "startup" in text and "2026" in text:
            return "digital health startups started in 2026"
        return None

    def _maybe_dispatch_browser(self, *, user_id: str, message: str, request_id: str | None) -> dict | None:
        normalized=" ".join(message.lower().split())
        if not re.search(r"\b(?:browser|website|web page|page|tab|navigate|visit|browse|instagram|amazon|youtube|facebook|github\.com|\.com|\.org|\.net)\b",normalized):return None
        if not re.search(r"\b(?:open|go to|visit|navigate|inspect|read|tell me what|click|fill|type|upload|download|back|forward|reload|close tab|search)\b",normalized):return None
        user=self.db.query(User).filter(User.id==user_id).first()
        if not user:return {"status":"failed","error":"authentication"}
        if re.fullmatch(r"(?:go )?back(?: in (?:the )?browser)?[.! ]*",normalized):capability,arguments="browser.back",{}
        elif re.fullmatch(r"(?:go )?forward(?: in (?:the )?browser)?[.! ]*",normalized):capability,arguments="browser.forward",{}
        elif re.search(r"\breload|refresh (?:the )?page\b",normalized):capability,arguments="browser.reload",{}
        elif re.search(r"\b(?:inspect|read|tell me what).*(?:page|website|screen)\b",normalized):capability,arguments="browser.inspect",{"goal":message}
        else:
            match=re.search(r"https?://[^\s]+|(?:[a-z0-9-]+\.)+(?:com|org|net|io|dev|ai)(?:/[^\s]*)?",message,re.I)
            aliases={"instagram":"https://www.instagram.com","amazon":"https://www.amazon.com","youtube":"https://www.youtube.com","facebook":"https://www.facebook.com"}
            url=match.group(0).rstrip(".,!?") if match else next((value for key,value in aliases.items() if key in normalized),None)
            if not url:return None
            capability,arguments="browser.navigate",{"url":url,"goal":message,"step":1}
        return BrowserAutomationService(self.db).dispatch(user,capability=capability,arguments=arguments,task_id=request_id)

    def _maybe_social_publish(self,*,user_id:str,message:str,device_id:str|None,media:dict|None)->dict|None:
        normalized=" ".join(message.lower().split());user=self.db.query(User).filter(User.id==user_id).first()
        if not user:return None
        service=SocialPublishingService(self.db)
        pending=self.db.query(SocialPublishTask).filter(SocialPublishTask.user_id==user_id,SocialPublishTask.status=="WAITING_FOR_CONFIRMATION").order_by(SocialPublishTask.created_at.desc()).first()
        if pending and re.fullmatch(r"(?:yes|confirm|post it|publish|go ahead|do it)[.! ]*",normalized):
            result=service.confirm(user,task_id=pending.task_id,device_id=device_id or pending.device_id)
            response="Publishing started. I will report success only after the website verifies the post." if result.get("status")=="queued" else f"I could not publish it: {result.get('error') or 'unknown error'}."
            return {"response":response,"summary":"Social publish confirmation processed.","data":result,"agents":["Friday"]}
        if pending and re.fullmatch(r"(?:no|cancel|not now|never mind)[.! ]*",normalized):
            pending.status="CANCELLED";self.db.commit();return {"response":"Okay, I cancelled the pending social post.","summary":"Social publish cancelled.","data":{"status":"cancelled"},"agents":["Friday"]}
        match=re.search(r"\b(?:post|publish|upload)\b.*\b(instagram|linkedin|facebook|x|twitter)\b|\b(instagram|linkedin|facebook|x|twitter)\b.*\b(?:post|publish|upload)\b",normalized)
        if not match:return None
        platform=(match.group(1) or match.group(2) or "").replace("twitter","x")
        result=service.prepare(user,prompt=message,platform=platform,media=media,device_id=device_id)
        if result.get("status")=="clarification_required":response=result["message"]
        elif result.get("status")=="waiting_for_confirmation":response=f"Your {platform.title()} post draft is ready. Review the preview while CEASER prepares the website's final publish step."
        else:response=f"I could not prepare that post: {result.get('error') or 'unknown error'}."
        return {"response":response,"summary":"Social post draft prepared." if result.get("status")=="waiting_for_confirmation" else "Social post needs attention.","data":result}

    def _maybe_github_write(self, *, user_id: str, message: str, conversation: Conversation | None) -> dict | None:
        normalized = " ".join(message.lower().split())
        pending = self._pending_github_action(conversation)
        affirmative = bool(re.fullmatch(r"(?:yes|confirm|go ahead|do it|proceed)[.! ]*", normalized))
        negative = bool(re.fullmatch(r"(?:no|cancel|not now|never mind)[.! ]*", normalized))
        if pending and negative:
            return {"response": "Okay, I cancelled the GitHub write.", "summary": "GitHub write cancelled.", "pending": None}
        if pending and affirmative:
            user = self.db.query(User).filter(User.id == user_id).first()
            if not user:
                return {"response": "I could not verify your CEASER account.", "summary": "GitHub write rejected.", "pending": None}
            capability = "git.set_remote" if pending["action"] == "create" else "project.export_files"
            devices = [item for item in DeviceGatewayService(self.db).availability(user_id, capability) if item.connected and item.authenticated and item.authorized]
            if len(devices) != 1:
                reason = "Connect an eligible Desktop Companion first." if not devices else "Choose one Desktop Companion before continuing."
                return {"response": reason, "summary": "GitHub write waiting for a device.", "pending": pending}
            result = GitHubProjectService(self.db).execute(
                user,
                action=pending["action"],
                device_id=devices[0].device_id,
                project=pending.get("project") or {},
                repository=pending.get("repository"),
                private=bool(pending.get("private", True)),
                confirmed=True,
                task_id=pending.get("task_id"),
            )
            if result.get("status") == "completed":
                data = result.get("data") or {}
                repository = ((data.get("repository") or {}).get("full_name") if isinstance(data.get("repository"), dict) else data.get("repository")) or pending.get("repository")
                return {"response": f"GitHub write completed and verified for {repository or 'the active project'}.", "summary": "GitHub write completed.", "pending": None}
            category = result.get("error") or "unknown"
            return {"response": f"GitHub write could not be completed. Safe error: {category}.", "summary": "GitHub write failed.", "pending": None}
        action = None
        if re.search(r"\bcreate\b.{0,50}\b(?:github )?(?:repository|repo)\b", normalized):
            action = "create"
        elif re.search(r"\bcommit\b.{0,30}\bpush\b", normalized):
            action = "commit_push"
        elif re.search(r"\bpush\b.{0,80}\b(?:github|project|changes|repo|repository)\b|\bpush this project\b", normalized):
            action = "push"
        if not action:
            return None
        name_match = re.search(r"(?:called|named|for)\s+([a-z0-9][a-z0-9 _.-]{1,80})", message, re.I)
        repository = name_match.group(1).strip(" .") if name_match and action == "create" else None
        pending = {
            "action": action,
            "repository": repository,
            "private": True,
            "project": {"project_name": None},
            "task_id": f"github_{uuid4().hex}",
        }
        label = "create a private GitHub repository" if action == "create" else "commit and push the active project" if action == "commit_push" else "push the active project to GitHub"
        return {"response": f"This will {label} using your connected GitHub account. Confirm?", "summary": "GitHub write awaiting confirmation.", "pending": pending}

    def _pending_github_action(self, conversation: Conversation | None) -> dict | None:
        if not conversation:
            return None
        for item in reversed(self.conversations.list_recent_messages(conversation.id, limit=8)):
            if item.role != "assistant":
                continue
            value = (item.extra_metadata or {}).get("pending_github_action")
            if isinstance(value, dict) and value.get("action") in {"create", "push", "commit_push"}:
                return value
            if "pending_github_action" in (item.extra_metadata or {}):
                return None
        return None

    def _maybe_dispatch_local_bolt(self, *, user_id: str, message: str, request_id: str | None) -> dict | None:
        lower_msg = message.lower()
        if any(w in lower_msg for w in ["compare", "comparison", "table", "difference", "explain", "what", "how", "why", "list", "python", "java"]):
            return None
        selection = self.specialist_agents.select(message)
        if selection.route != "SPECIALIST" or "bolt" not in selection.agent_ids:
            return None
        if re.search(r"\b(plan|strategy|roadmap|architecture|proposal)\b", message, re.I) and not re.search(r"\b(code|implement|develop|website|application|app|api)\b", message, re.I):
            return None
        user = self.db.query(User).filter(User.id == user_id).first()
        if not user:
            return None
        try:
            return LocalBoltDispatcher(self.db).dispatch(user, message, task_id=request_id)
        except (ValueError, RuntimeError):
            return {"status": "failed", "reason": "bolt_plan_invalid"}

    def _build_integration_tools_context(self, user_id: str) -> dict:
        """Build integration tools context for LLM tool calling.

        Args:
            user_id: User ID

        Returns:
            Context dict with integration_tools key if tools available
        """
        from app.services.integrations.integration_tool_service import IntegrationToolService
        from app.intelligence.ai.model_router.models import ToolDefinition

        tool_service = IntegrationToolService(self.db)
        tools = tool_service.get_available_tools(user_id)

        if not tools:
            return {}

        # Convert to OpenAI-compatible tool format
        tool_defs = []
        for t in tools:
            tool_defs.append({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            })

        return {"integration_tools": tool_defs, "tools": tool_defs}
