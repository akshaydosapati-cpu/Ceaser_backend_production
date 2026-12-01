from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from time import perf_counter
from typing import Any

import httpx

from app.core.config.settings import settings
from app.intelligence.ai.errors import AIServiceUnavailableError
from app.intelligence.ai.llm.base import LLMProvider
from app.intelligence.ai.llm.http_errors import ai_error_from_http_error, ai_error_from_status

logger = logging.getLogger(__name__)


class GroqProvider(LLMProvider):
    endpoint = "https://api.groq.com/openai/v1/chat/completions"
    default_model = settings.groq_model

    async def generate(
        self,
        *,
        instructions: str,
        input_text: str,
        model: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        messages: list[dict[str, Any]] | None = None,
        trace: dict[str, Any] | None = None,
    ) -> str:
        self.last_tool_calls = []
        data = await self._post(
            model=model or settings.groq_model,
            instructions=instructions,
            input_text=input_text,
            temperature=temperature if temperature is not None else 0.3,
            max_tokens=max_output_tokens or settings.openai_max_tokens,
            tools=tools,
            messages=messages,
        )
        choices = data.get("choices") or []
        msg = (choices[0].get("message") or {}) if choices else {}
        raw_tool_calls = msg.get("tool_calls")
        if raw_tool_calls:
            self.last_tool_calls = self._parse_message_tool_calls(raw_tool_calls)
        if trace is not None:
            trace["tool_calls"] = list(self.last_tool_calls)
            trace["response_had_content"] = bool(msg.get("content"))
            trace["response_had_tool_calls"] = bool(self.last_tool_calls)
            trace["response_had_reasoning"] = bool(msg.get("reasoning") or msg.get("reasoning_content"))
            finish_reason = choices[0].get("finish_reason") if choices else None
            if finish_reason:
                trace["finish_reason"] = str(finish_reason)
        return self._extract_text(data)

    async def generate_json(
        self,
        *,
        instructions: str,
        input_text: str,
        schema: dict[str, Any],
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        schema_instruction = (
            f"{instructions}\n\nReturn valid JSON only. The JSON must match this schema intent:\n"
            f"{json.dumps(schema, ensure_ascii=True)}"
        )
        data = await self._post(
            model=model or settings.groq_model,
            instructions=schema_instruction,
            input_text=input_text,
            temperature=0.2,
            max_tokens=settings.openai_max_tokens,
            response_format={"type": "json_object"},
            tools=tools,
        )
        return json.loads(self._extract_text(data))

    async def stream(
        self,
        *,
        instructions: str,
        input_text: str,
        model: str | None = None,
        max_output_tokens: int | None = None,
        trace: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        messages: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[str]:
        if not settings.groq_api_key:
            raise AIServiceUnavailableError("GROQ_API_KEY is not configured.", retryable=False, provider="groq", category="configuration")
        self.last_tool_calls = []
        payload: dict[str, Any] = {
            "model": model or settings.groq_model,
            "messages": messages if messages is not None else [
                {"role": "system", "content": instructions},
                {"role": "user", "content": input_text},
            ],
            "temperature": 0.3,
            "max_tokens": max_output_tokens or settings.openai_max_tokens,
            "stream": True,
        }
        if tools:
            payload["tools"] = self._wire_tools(tools)
        if self._uses_gpt_oss_tool_context(payload["model"], tools, messages):
            payload["reasoning_effort"] = "low"
        try:
            timeout = httpx.Timeout(
                connect=settings.llm_connect_timeout_seconds,
                read=min(settings.llm_first_token_timeout_seconds, 4.0),
                write=settings.llm_total_timeout_seconds,
                pool=settings.llm_total_timeout_seconds,
            )
            async with self.http_session(timeout=timeout) as client:
                connect_started = perf_counter()
                if trace is not None:
                    trace["stream_opened"] = False
                    trace["stream_completed"] = False
                    trace["stream_cancelled"] = False
                    trace["stream_error_type"] = None
                async with client.stream(
                    "POST",
                    self.endpoint,
                    headers={"Authorization": f"Bearer {settings.groq_api_key}"},
                    json=payload, timeout=timeout,
                ) as response:
                    if response.status_code >= 400:
                        error_body = (await response.aread()).decode("utf-8", errors="replace")
                        logger.error("Groq stream failed: status=%s body=%s", response.status_code, error_body[:1200])
                        raise ai_error_from_status(
                            status_code=response.status_code,
                            body=error_body[:1200],
                            provider="groq",
                        )
                    if trace is not None:
                        trace["stream_opened"] = True
                        trace["provider_connect_ms"] = round((perf_counter() - connect_started) * 1000, 2)
                        if "request_id" in trace:
                            logger.info(
                                "ceaser_stream_stage request_id=%s stage=provider_connected provider=groq model=%s provider_connect_ms=%s",
                                trace["request_id"],
                                model or settings.groq_model,
                                trace["provider_connect_ms"],
                            )
                    accumulated_tool_calls: dict[int, dict[str, Any]] = {}
                    response_had_content = False
                    response_had_reasoning = False
                    async for line in response.aiter_lines():
                        if not line or not line.startswith("data: "):
                            continue
                        data = line[6:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data)
                        except json.JSONDecodeError:
                            continue
                        if trace is not None:
                            reason = ((chunk.get("choices") or [{}])[0]).get("finish_reason")
                            if reason:
                                trace["finish_reason"] = str(reason)
                        delta = ((chunk.get("choices") or [{}])[0].get("delta") or {})
                        content = delta.get("content")
                        if isinstance(content, str) and content:
                            response_had_content = True
                            yield content
                        if delta.get("reasoning") or delta.get("reasoning_content"):
                            response_had_reasoning = True
                        tool_call_deltas = delta.get("tool_calls")
                        if isinstance(tool_call_deltas, list):
                            for tc in tool_call_deltas:
                                idx = tc.get("index", 0)
                                if idx not in accumulated_tool_calls:
                                    accumulated_tool_calls[idx] = {
                                        "id": tc.get("id") or "",
                                        "type": tc.get("type") or "function",
                                        "name": (tc.get("function") or {}).get("name") or "",
                                        "arguments": (tc.get("function") or {}).get("arguments") or "",
                                    }
                                else:
                                    if tc.get("id"):
                                        accumulated_tool_calls[idx]["id"] = tc.get("id")
                                    fn = tc.get("function") or {}
                                    if fn.get("name"):
                                        accumulated_tool_calls[idx]["name"] += fn.get("name")
                                    if fn.get("arguments"):
                                        accumulated_tool_calls[idx]["arguments"] += fn.get("arguments")
                    if accumulated_tool_calls:
                        self.last_tool_calls = self._finalize_tool_calls(accumulated_tool_calls)
                    if trace is not None:
                        trace["tool_calls"] = list(self.last_tool_calls)
                        trace["response_had_content"] = response_had_content
                        trace["response_had_tool_calls"] = bool(self.last_tool_calls)
                        trace["response_had_reasoning"] = response_had_reasoning
                        trace["stream_completed"] = True
        except (asyncio.CancelledError, GeneratorExit):
            if trace is not None:
                trace["stream_cancelled"] = True
                trace["stream_error_type"] = "cancelled"
            logger.warning("Groq stream cancelled.")
            raise
        except AIServiceUnavailableError as exc:
            if trace is not None:
                trace["stream_error_type"] = exc.category or exc.__class__.__name__
            raise
        except httpx.HTTPStatusError as exc:
            logger.error("Groq stream failed: status=%s", exc.response.status_code)
            if trace is not None:
                trace["stream_error_type"] = "http_status"
            raise ai_error_from_http_error(exc, provider="groq") from exc
        except httpx.TimeoutException as exc:
            logger.error("Groq stream timeout error: %s", repr(exc))
            if trace is not None:
                trace["stream_error_type"] = "timeout"
            raise ai_error_from_http_error(exc, provider="groq") from exc
        except httpx.RequestError as exc:
            logger.error("Groq stream network error: %s", repr(exc))
            if trace is not None:
                trace["stream_error_type"] = exc.__class__.__name__
            raise ai_error_from_http_error(exc, provider="groq") from exc

    async def _post(
        self,
        *,
        model: str,
        instructions: str,
        input_text: str,
        temperature: float,
        max_tokens: int,
        response_format: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        messages: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if not settings.groq_api_key:
            raise AIServiceUnavailableError("GROQ_API_KEY is not configured.", retryable=False, provider="groq", category="configuration")
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages if messages is not None else [
                {"role": "system", "content": instructions},
                {"role": "user", "content": input_text},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format:
            payload["response_format"] = response_format
        if tools:
            payload["tools"] = self._wire_tools(tools)
        if self._uses_gpt_oss_tool_context(payload["model"], tools, messages):
            payload["reasoning_effort"] = "low"
        try:
            timeout = httpx.Timeout(
                connect=settings.llm_connect_timeout_seconds,
                read=settings.llm_total_timeout_seconds,
                write=settings.llm_total_timeout_seconds,
                pool=settings.llm_total_timeout_seconds,
            )
            async with self.http_session(timeout=timeout) as client:
                response = await client.post(
                    self.endpoint,
                    headers={"Authorization": f"Bearer {settings.groq_api_key}"},
                    json=payload, timeout=timeout,
                )
                response.raise_for_status()
                return response.json()
        except httpx.HTTPStatusError as exc:
            logger.error("Groq generation failed: status=%s body=%s", exc.response.status_code, exc.response.text[:1200])
            raise ai_error_from_http_error(exc, provider="groq") from exc
        except httpx.RequestError as exc:
            logger.error("Groq generation network error: %s", repr(exc))
            raise ai_error_from_http_error(exc, provider="groq") from exc

    @staticmethod
    def _finalize_tool_calls(accumulated: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
        tool_calls: list[dict[str, Any]] = []
        for idx in sorted(accumulated.keys()):
            raw = accumulated[idx]
            raw_args = raw.get("arguments", "")
            try:
                args = json.loads(raw_args) if raw_args else {}
            except Exception:
                args = {"_raw": raw_args}
            tool_calls.append({
                "id": raw.get("id") or f"call_{idx}",
                "type": raw.get("type") or "function",
                "name": raw.get("name") or "",
                "arguments": args,
                "raw_arguments": raw_args,
            })
        return tool_calls

    @staticmethod
    def _parse_message_tool_calls(raw_tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
        tool_calls: list[dict[str, Any]] = []
        for idx, tc in enumerate(raw_tool_calls):
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments") or ""
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
            except Exception:
                args = {"_raw": raw_args}
            tool_calls.append({
                "id": tc.get("id") or f"call_{idx}",
                "type": tc.get("type") or "function",
                "name": fn.get("name") or "",
                "arguments": args,
                "raw_arguments": raw_args if isinstance(raw_args, str) else json.dumps(raw_args),
            })
        return tool_calls

    @staticmethod
    def _uses_gpt_oss_tool_context(
        model: Any,
        tools: list[Any] | None,
        messages: list[dict[str, Any]] | None,
    ) -> bool:
        has_tool_result = any(message.get("role") == "tool" for message in (messages or []))
        return (bool(tools) or has_tool_result) and str(model).lower().startswith("openai/gpt-oss-")

    @staticmethod
    def _wire_tools(tools: list[Any]) -> list[dict[str, Any]]:
        wired: list[dict[str, Any]] = []
        for tool in tools:
            if isinstance(tool, dict) and tool.get("type") == "function" and isinstance(tool.get("function"), dict):
                wired.append(tool)
                continue
            name = getattr(tool, "name", None)
            description = getattr(tool, "description", None)
            parameters = getattr(tool, "parameters", None)
            if isinstance(name, str) and isinstance(description, str) and isinstance(parameters, dict):
                wired.append({
                    "type": "function",
                    "function": {"name": name, "description": description, "parameters": parameters},
                })
                continue
            raise AIServiceUnavailableError(
                "Groq received a tool definition it cannot serialize.",
                retryable=False,
                provider="groq",
                category="invalid_request",
            )
        return wired

    def _extract_text(self, data: dict[str, Any]) -> str:
        choices = data.get("choices") or []
        if not choices:
            return ""
        content = choices[0].get("message", {}).get("content")
        return content.strip() if isinstance(content, str) else ""
