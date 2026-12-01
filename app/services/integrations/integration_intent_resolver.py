from __future__ import annotations

from dataclasses import dataclass, field
import re


@dataclass(frozen=True)
class IntegrationIntent:
    provider: str
    capability: str
    entities: dict[str, str] = field(default_factory=dict)
    confidence: float = 0.8
    needs_clarification: bool = False


class IntegrationIntentResolver:
    """Resolve natural-language integration requests into provider capabilities."""

    def resolve(self, message: str) -> IntegrationIntent | None:
        normalized = message.lower().strip()
        provider = self._explicit_provider(normalized)
        if provider == "gmail":
            return self._gmail_intent(message, normalized)
        if provider == "google-calendar":
            return self._calendar_intent(message, normalized)
        if provider == "google-drive":
            return self._drive_intent(message, normalized)
        if provider == "google-tasks":
            return self._tasks_intent(message, normalized)
        if provider == "google-classroom":
            return self._classroom_intent(message, normalized)
        if provider == "github":
            return self._github_intent(message, normalized)
        if provider == "notion":
            return self._notion_intent(message, normalized)
        return None

    def _explicit_provider(self, text: str) -> str | None:
        if re.search(r"\b(?:gmail|gmails|google\s+mail|gmail\s+account|email|emails|email\s+messages|inbox|my\s+mail|mail)\b", text):
            return "gmail"
        if re.search(r"\b(?:google\s+calend[ae]r|my\s+calend[ae]r|calend[ae]r)\b", text):
            return "google-calendar"
        if re.search(r"\b(?:google\s+drive|drive files?|my drive|docs?|sheets?|slides?|pdf|file|files|document|documents)\b", text):
            return "google-drive"
        if re.search(r"\b(?:google\s+tasks|my\s+tasks|task lists?|tasks app|my\s+todos?|my\s+to-dos?|to-do lists?)\b", text):
            return "google-tasks"
        if re.search(r"\b(?:google\s+classroom|classroom|courses?|coursework|assignments?)\b", text):
            return "google-classroom"
        if self._is_github_request(text):
            return "github"
        if self._is_notion_request(text):
            return "notion"
        return None

    def _gmail_intent(self, message: str, normalized: str) -> IntegrationIntent:
        query = self._gmail_query(message)
        entities = {"query": query} if query else {}
        if self._asks_for_specific_content(normalized):
            return IntegrationIntent("gmail", "email.get_message", entities, 0.9)
        return IntegrationIntent("gmail", "email.read_emails", entities, 0.9)

    def _calendar_intent(self, message: str, normalized: str) -> IntegrationIntent:
        entities: dict[str, str] = {}
        query = self._calendar_query(message)
        if query:
            entities["query"] = query
        if re.search(r"\b(?:create|add|schedule|new)\b", normalized):
            return IntegrationIntent("google-calendar", "calendar.create_event", entities, 0.78)
        if re.search(r"\b(?:update|move|reschedule|change)\b", normalized):
            return IntegrationIntent("google-calendar", "calendar.update_event", entities, 0.78)
        return IntegrationIntent("google-calendar", "calendar.find_event", entities, 0.93)

    def _drive_intent(self, message: str, normalized: str) -> IntegrationIntent:
        query = self._drive_query(message)
        entities = {"query": query} if query else {}
        if self._asks_for_specific_content(normalized):
            return IntegrationIntent("google-drive", "drive.get_file_content", entities, 0.9)
        return IntegrationIntent("google-drive", "drive.search_files", entities, 0.9)

    def _tasks_intent(self, message: str, normalized: str) -> IntegrationIntent:
        query = self._tasks_query(message)
        entities = {"query": query} if query else {}
        return IntegrationIntent("google-tasks", "tasks.read_tasks", entities, 0.94)

    def _classroom_intent(self, message: str, normalized: str) -> IntegrationIntent:
        query = self._classroom_query(message)
        entities = {"query": query} if query else {}
        return IntegrationIntent("google-classroom", "classroom.read_courses", entities, 0.9)

    def _is_github_request(self, text: str) -> bool:
        return bool(
            re.search(r"\b(?:github|git hub|repository|repositories|repo|repos|readme|codebase)\b", text)
            or (
                re.search(r"\b(?:commit|commits|issue|issues|pull request|pull requests|pr|prs)\b", text)
                and re.search(r"\b(?:project|projects|repository|repositories|repo|repos|codebase)\b", text)
            )
        )

    def _github_intent(self, message: str, normalized: str) -> IntegrationIntent:
        repository_query = self._github_repository_query(message)
        entities = {"repository_query": repository_query} if repository_query else {}
        if re.search(r"\b(?:commit|commits|change|changes|recent changes)\b", normalized):
            return IntegrationIntent("github", "github.list_commits", entities, 0.94)
        if re.search(r"\b(?:issue|issues)\b", normalized):
            return IntegrationIntent("github", "github.list_issues", entities, 0.94)
        if re.search(r"\b(?:pull request|pull requests|pr|prs)\b", normalized):
            return IntegrationIntent("github", "github.list_pull_requests", entities, 0.94)
        if re.search(r"\b(?:readme|read me)\b", normalized) and re.search(r"\b(?:list|repositories|repos|which ones|which repositories|which repos|all)\b", normalized):
            return IntegrationIntent("github", "github.list_repositories", {"include_readme": "true"}, 0.92)
        if re.search(r"\b(?:readme|read me|explain|describe|summarize|summary)\b", normalized) and repository_query:
            return IntegrationIntent("github", "github.get_readme", entities, 0.9)
        if re.search(r"\b(?:summarize|summary|overview|working on|projects)\b", normalized):
            return IntegrationIntent("github", "github.summarize_repositories", entities, 0.88)
        if re.search(r"\b(?:find|search|related|called|named)\b", normalized) and repository_query:
            return IntegrationIntent("github", "github.resolve_repository", entities, 0.9)
        return IntegrationIntent("github", "github.list_repositories", entities, 0.82)

    def _github_repository_query(self, message: str) -> str:
        cleaned = re.sub(
            r"\b(?:github|git hub|my|repository|repositories|repo|repos|commit|commits|issue|issues|pull|request|requests|prs|readme|codebase|read|find|search|show|list|summarize|summary|explain|use|check|sync|what|are|is|connected|to|from|in|account|visible|related|about|called|named|project|projects|of|for|the)\b",
            " ",
            message,
            flags=re.I,
        )
        cleaned = re.sub(r"\b(?:and tell me|which ones?|have|has|with|without|content|contents?)\b", " ", cleaned, flags=re.I)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" .?!:\"'")
        return cleaned if len(cleaned) >= 3 else ""

    def _is_notion_request(self, text: str) -> bool:
        return bool(
            re.search(r"\b(?:notion|notion workspace|notion database|notion page|workspace members|workspace users)\b", text)
            or re.search(r"\b(?:add|create|make|insert|new)\b.{0,80}\b(?:task|todo|to-do)\b.{0,40}\bnotion\b", text)
        )

    def _notion_intent(self, message: str, normalized: str) -> IntegrationIntent:
        query = self._notion_query(message)
        entities = {"query": query} if query else {}
        if re.search(r"\b(?:add|create|make|insert|new)\b.{0,80}\b(?:task|todo|to-do)\b", normalized):
            return IntegrationIntent("notion", "notion.create_task", self._notion_create_task_entities(message), 0.9)
        if re.search(r"\b(?:member|members|users|people|team)\b", normalized) and not re.search(r"\b(?:task|tasks|assigned|assignee|assignment)\b", normalized):
            return IntegrationIntent("notion", "notion.list_members", {}, 0.95)
        if re.search(r"\b(?:task|tasks|todo|to-do|assigned|assignee|assignment|owner|owners)\b", normalized):
            return IntegrationIntent("notion", "notion.list_tasks", entities, 0.93)
        if re.search(r"\b(?:database|databases)\b", normalized):
            return IntegrationIntent("notion", "notion.list_databases", entities, 0.9)
        if self._asks_for_specific_content(normalized):
            return IntegrationIntent("notion", "notion.search_pages", entities, 0.88)
        if re.search(r"\b(?:find|search)\b", normalized) and query:
            return IntegrationIntent("notion", "notion.search_pages", entities, 0.88)
        return IntegrationIntent("notion", "notion.list_pages", entities, 0.82)

    def _notion_query(self, message: str) -> str:
        cleaned = re.sub(
            r"\b(?:notion|my|workspace|context|page|pages|database|databases|docs|documents|notes|read|find|search|show|list|summarize|summary|explain|use|check|sync|what|are|is|connected|to|from|in|account|ceaser|task|tasks|assigned|assignee|member|members)\b",
            " ",
            message,
            flags=re.I,
        )
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" .?!:\"'")
        return cleaned if len(cleaned) >= 3 else ""

    def _notion_create_task_entities(self, message: str) -> dict[str, str]:
        entities: dict[str, str] = {}
        title_match = re.search(
            r"\b(?:task|todo|to-do)\b(?:\s+(?:called|named|as|title[d]?))?\s+(.+?)(?:\s+(?:and\s+)?(?:assign|assigned|owner|to member|to)\b|\s+(?:due|deadline|by)\b|$)",
            message,
            flags=re.I,
        )
        if title_match:
            title = re.sub(r"^\s*(?:called|named|as)\s+", "", title_match.group(1), flags=re.I).strip(" .?!:\"'")
            if title:
                entities["task_title"] = title
        assignee_match = re.search(r"\b(?:assign|assigned|owner|to member|to)\s+(?:it\s+)?(?:to\s+)?(.+?)(?:\s+(?:due|deadline|by)\b|$)", message, flags=re.I)
        if assignee_match:
            assignee = re.sub(r"\b(?:member|user|workspace|in notion|on notion)\b", " ", assignee_match.group(1), flags=re.I)
            assignee = re.sub(r"\s+", " ", assignee).strip(" .?!:\"'")
            if assignee:
                entities["assignee_query"] = assignee
        due_match = re.search(r"\b(?:due|deadline|by)\s+([A-Za-z0-9, -]{3,40})", message, flags=re.I)
        if due_match:
            entities["due"] = due_match.group(1).strip(" .?!:\"'")
        status_match = re.search(r"\b(?:status|stage)\s+(?:as|to)?\s*([A-Za-z -]{2,30})", message, flags=re.I)
        if status_match:
            entities["status"] = status_match.group(1).strip(" .?!:\"'")
        return entities

    def _asks_for_specific_content(self, text: str) -> bool:
        return bool(re.search(r"\b(?:summarize|summary|what does|what is|read|open|content|contents|tell me about|explain)\b", text))

    def _gmail_query(self, message: str) -> str:
        return self._clean_query(message, r"gmail|gmails|google|email|emails|inbox|message|messages|mail|account|check|show|latest|new|summarize|summary|read|find|from|the|my|me|what|does|say")

    def _drive_query(self, message: str) -> str:
        return self._clean_query(message, r"google|drive|file|files|document|documents|pdf|doc|docs|sheet|sheets|check|show|search|find|summarize|summary|read|open|the|my|from|what|is|it")

    def _calendar_query(self, message: str) -> str:
        return self._clean_query(message, r"google|calendar|calender|event|events|meeting|meetings|schedule|scheduled|check|show|list|find|what|do|have|my|today|tomorrow|upcoming|next|free|available|am|i")

    def _tasks_query(self, message: str) -> str:
        return self._clean_query(message, r"google|tasks|task|todo|to-do|check|show|list|find|incomplete|complete|due|today|my|ok")

    def _classroom_query(self, message: str) -> str:
        return self._clean_query(message, r"google|classroom|course|courses|coursework|assignment|assignments|check|show|list|find|my")

    def _clean_query(self, message: str, stop_pattern: str) -> str:
        cleaned = re.sub(rf"\b(?:{stop_pattern})\b", " ", message, flags=re.I)
        cleaned = re.sub(r"\b(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|one|it|that|this)\b", " ", cleaned, flags=re.I)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" .?!:\"'")
        return cleaned if len(cleaned) >= 3 else ""
