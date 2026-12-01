from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator
from typing import Any

import boto3
from botocore.exceptions import ClientError, BotoCoreError

from app.core.config.settings import settings
from app.intelligence.ai.errors import AIServiceUnavailableError
from app.intelligence.ai.llm.base import LLMProvider

logger = logging.getLogger(__name__)
_quota_blocked_until = 0.0


class BedrockProvider(LLMProvider):
    """AWS Bedrock LLM Provider - Primary provider for CEASER."""

    default_model = settings.bedrock_model
    provider_id = "bedrock"

    def __init__(self):
        """Initialize Bedrock client with AWS credentials."""
        self.client = None
        self._initialize_client()

    def _initialize_client(self) -> None:
        """Initialize boto3 Bedrock runtime client."""
        try:
            if settings.bedrock_use_presigned_url and settings.bedrock_presigned_url:
                self.client = boto3.client(
                    "bedrock-runtime",
                    region_name=settings.bedrock_region,
                    endpoint_url=settings.bedrock_endpoint_url,
                )
            else:
                self.client = boto3.client(
                    "bedrock-runtime",
                    region_name=settings.bedrock_region,
                    aws_access_key_id=settings.bedrock_access_key_id,
                    aws_secret_access_key=settings.bedrock_secret_access_key,
                    aws_session_token=settings.bedrock_session_token,
                )
        except Exception as e:
            raise AIServiceUnavailableError(f"Bedrock initialization failed: {str(e)}", retryable=False, provider="bedrock")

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
        """Generate text using Bedrock model."""
        # Tools are not supported by Bedrock adapter - ignore them
        if tools:
            logger.warning("Bedrock generate: tools ignored (not supported)")

        model_id = model or settings.bedrock_model
        if not model_id:
            raise AIServiceUnavailableError("Bedrock model not configured", retryable=False, provider="bedrock")

        try:
            body = self._prepare_request_body(
                instructions=instructions,
                input_text=input_text,
                temperature=temperature if temperature is not None else settings.bedrock_temperature,
                max_tokens=max_output_tokens or settings.bedrock_max_tokens,
                model_id=model_id,
            )

            response = self.client.invoke_model(
                modelId=model_id,
                body=json.dumps(body),
                contentType="application/json",
                accept="application/json",
            )

            response_body = json.loads(response["body"].read())
            text = self._extract_text(response_body, model_id)

            if not isinstance(text, str) or not text.strip():
                raise AIServiceUnavailableError(
                    "Bedrock returned empty response",
                    retryable=True,
                    provider="bedrock",
                    category="empty_output",
                )

            return text.strip()

        except ClientError as e:
            error_code = e.response["Error"]["Code"]
            error_message = e.response["Error"]["Message"]

            category = self._categorize_error(error_code)
            retryable = category not in {"authentication", "configuration"}

            raise AIServiceUnavailableError(
                f"Bedrock error: {error_code} - {error_message}",
                retryable=retryable,
                provider="bedrock",
                category=category,
            )
        except BotoCoreError as e:
            raise AIServiceUnavailableError(
                f"Bedrock connection error: {str(e)}",
                retryable=True,
                provider="bedrock",
                category="network_error",
            )
        except Exception as e:
            raise AIServiceUnavailableError(
                f"Bedrock unexpected error: {str(e)}",
                retryable=True,
                provider="bedrock",
                category="unknown",
            )

    async def generate_json(
        self,
        *,
        instructions: str,
        input_text: str,
        schema: dict[str, Any],
        model: str | None = None,
    ) -> dict[str, Any]:
        """Generate JSON output using Bedrock model."""
        schema_instruction = (
            f"{instructions}\n\nReturn valid JSON only. The JSON must match this schema:\n"
            f"{json.dumps(schema, ensure_ascii=True)}"
        )

        text = await self.generate(
            instructions=schema_instruction,
            input_text=input_text,
            model=model,
            temperature=0.2,
        )

        return json.loads(text)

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
        """Stream text generation using Bedrock model."""
        if not settings.bedrock_access_key_id and not settings.bedrock_use_presigned_url:
            raise AIServiceUnavailableError("Bedrock credentials not configured", retryable=False, provider="bedrock")

        model_id = model or settings.bedrock_model

        try:
            body = self._prepare_request_body(
                instructions=instructions,
                input_text=input_text,
                temperature=settings.bedrock_temperature,
                max_tokens=max_output_tokens or settings.bedrock_max_tokens,
                model_id=model_id,
            )

            response = self.client.invoke_model_with_response_stream(
                modelId=model_id,
                body=json.dumps(body),
                contentType="application/json",
            )

            for event in response.get("body"):
                if "chunk" in event:
                    chunk_data = json.loads(event["chunk"]["bytes"])
                    text = self._extract_text_from_chunk(chunk_data, model_id)
                    if text:
                        yield text

        except Exception as e:
            raise AIServiceUnavailableError(
                f"Bedrock streaming failed: {str(e)}",
                retryable=True,
                provider="bedrock",
            )

    def _prepare_request_body(
        self,
        *,
        instructions: str,
        input_text: str,
        temperature: float,
        max_tokens: int,
        model_id: str,
    ) -> dict[str, Any]:
        """Prepare request body based on model family."""
        if "claude" in model_id.lower():
            return {
                "anthropic_version": "bedrock-2023-06-01",
                "max_tokens": max_tokens,
                "temperature": temperature,
                "system": instructions,
                "messages": [
                    {
                        "role": "user",
                        "content": input_text,
                    }
                ],
            }
        elif "titan" in model_id.lower():
            return {
                "inputText": f"{instructions}\n\n{input_text}",
                "textGenerationConfig": {
                    "maxTokenCount": max_tokens,
                    "temperature": temperature,
                    "topP": 0.9,
                },
            }
        elif "llama" in model_id.lower():
            return {
                "prompt": f"{instructions}\n\n{input_text}",
                "max_gen_len": max_tokens,
                "temperature": temperature,
                "top_p": 0.9,
            }
        elif "mistral" in model_id.lower():
            return {
                "prompt": f"[INST] {instructions}\n\n{input_text} [/INST]",
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": 0.9,
            }
        else:
            # Default to Claude format for unknown models
            return {
                "anthropic_version": "bedrock-2023-06-01",
                "max_tokens": max_tokens,
                "temperature": temperature,
                "system": instructions,
                "messages": [
                    {
                        "role": "user",
                        "content": input_text,
                    }
                ],
            }

    def _extract_text(self, response_body: dict[str, Any], model_id: str) -> str:
        """Extract text from Bedrock response based on model."""
        if "claude" in model_id.lower():
            if "content" in response_body and response_body["content"]:
                return response_body["content"][0].get("text", "")
        elif "titan" in model_id.lower():
            if "results" in response_body and response_body["results"]:
                return response_body["results"][0].get("outputText", "")
        elif "llama" in model_id.lower():
            return response_body.get("generation", "")
        elif "mistral" in model_id.lower():
            if "outputs" in response_body and response_body["outputs"]:
                return response_body["outputs"][0].get("text", "")

        return ""

    def _extract_text_from_chunk(self, chunk_data: dict[str, Any], model_id: str) -> str:
        """Extract text from streaming chunk."""
        if "claude" in model_id.lower():
            if "delta" in chunk_data and "text" in chunk_data["delta"]:
                return chunk_data["delta"]["text"]
        elif "titan" in model_id.lower():
            if "outputText" in chunk_data:
                return chunk_data["outputText"]
        elif "llama" in model_id.lower():
            # Llama models use 'generation' key
            if "generation" in chunk_data:
                return chunk_data["generation"]
            # Also check for 'chunk' key which might be used by some Llama implementations
            if "chunk" in chunk_data and "bytes" in chunk_data["chunk"]:
                # This is the EventStream chunk format
                try:
                    chunk_text = json.loads(chunk_data["chunk"]["bytes"])
                    return chunk_text.get("generation", "")
                except (json.JSONDecodeError, KeyError):
                    pass
        elif "mistral" in model_id.lower():
            if "outputs" in chunk_data and chunk_data["outputs"]:
                return chunk_data["outputs"][0].get("text", "")

        return ""

    @staticmethod
    def _reject_unsupported_tools(tools: list[dict[str, Any]] | None) -> None:
        if tools:
            raise AIServiceUnavailableError(
                "Bedrock adapter does not support explicit tools.",
                retryable=False,
                provider="bedrock",
                category="unsupported_tools",
            )

    @staticmethod
    def _categorize_error(error_code: str) -> str:
        """Categorize Bedrock error codes."""
        error_mapping = {
            "AccessDenied": "authentication",
            "InvalidParameterException": "configuration",
            "ResourceNotFoundException": "configuration",
            "ThrottlingException": "rate_limit",
            "ServiceUnavailableException": "provider_unavailable",
            "InternalServerError": "provider_unavailable",
            "ValidationException": "configuration",
        }
        return error_mapping.get(error_code, "unknown")

    async def aclose(self) -> None:
        """Close the Bedrock client connection."""
        if self.client:
            self.client.close()
