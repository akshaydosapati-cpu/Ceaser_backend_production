from __future__ import annotations

import logging

from app.core.config.settings import settings
from app.intelligence.ai.llm.base import LLMProvider
from app.intelligence.ai.model_router import ModelRequest, ModelRouter


logger = logging.getLogger(__name__)


class LLMRegistry:
    def __init__(self) -> None:
        logger.info("🔍 LLMRegistry.__init__() starting...")
        self.router = ModelRouter()
        logger.info("🔍 LLMRegistry.__init__() completed")
        logger.info("🔍 PROVIDER_FACTORIES in registry: %s", list(self.router.provider_factories.keys()))

    def candidates(self, max_count: int = 2, request: ModelRequest | None = None) -> list[tuple[str, LLMProvider]]:
        return [(name, provider) for name, provider in self.router.candidates(max_count=max_count, request=request)]

    def model_candidates(self, request: ModelRequest, max_count: int = 2):
        return self.router.model_candidates(request, max_count=max_count)

    def production(self) -> LLMProvider:
        candidates = self.candidates(max_count=1)
        if candidates:
            return candidates[0][1]
        return self.fallback()

    def fallback(self) -> LLMProvider:
        candidates = self.candidates(max_count=max(1, settings.llm_max_fallbacks + 1))
        if len(candidates) > 1:
            return candidates[1][1]
        raise RuntimeError("No LLM fallback provider is configured")

    @property
    def last_selected_provider_names(self) -> list[str]:
        return self.router.last_selected

    def health_snapshot(self) -> dict[str, dict[str, object]]:
        return self.router.snapshot()

    async def aclose(self) -> None:
        await self.router.aclose()


llm_registry = LLMRegistry()
