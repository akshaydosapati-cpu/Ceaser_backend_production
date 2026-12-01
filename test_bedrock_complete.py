#!/usr/bin/env python3
"""
Complete Bedrock diagnostic test.
Tests: settings loading, model registry, router selection, and actual generation.
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

print("=" * 80)
print("BEDROCK COMPLETE DIAGNOSTIC TEST")
print("=" * 80)

# TEST 1: Settings Loading
print("\n[TEST 1] Settings Loading")
print("-" * 80)
from app.core.config.settings import settings

print(f"✓ LLM_PROVIDER: {settings.llm_provider}")
print(f"✓ LLM_DISABLED_MODELS: {settings.llm_disabled_models_raw}")
print(f"✓ BEDROCK_MODEL: {settings.bedrock_model[:50]}..." if settings.bedrock_model else "✗ BEDROCK_MODEL: NOT SET")
print(f"✓ BEDROCK_REGION: {settings.bedrock_region}")
print(f"✓ BEDROCK_ACCESS_KEY: {'SET' if settings.bedrock_access_key_id else 'NOT SET'}")
print(f"✓ BEDROCK_SECRET_KEY: {'SET' if settings.bedrock_secret_access_key else 'NOT SET'}")

if not settings.bedrock_model or not settings.bedrock_access_key_id:
    print("\n❌ BEDROCK CREDENTIALS MISSING - Cannot continue")
    sys.exit(1)

# TEST 2: Registry - Check if Bedrock is enabled/available
print("\n[TEST 2] Model Registry")
print("-" * 80)
from app.intelligence.ai.model_router.registry import configured_models

models = configured_models()
print(f"✓ Total models configured: {len(models)}")

bedrock_models = [m for m in models if m.provider_id == "bedrock"]
if not bedrock_models:
    print("❌ NO BEDROCK MODELS in registry")
    sys.exit(1)

bedrock = bedrock_models[0]
print(f"✓ Bedrock model found: {bedrock.model_id}")
print(f"  - enabled: {bedrock.enabled}")
print(f"  - available: {bedrock.available}")
print(f"  - capabilities: {bedrock.capabilities}")

if not bedrock.available:
    print("❌ BEDROCK MARKED AS NOT AVAILABLE")
    sys.exit(1)

# TEST 3: Router - Check selection
print("\n[TEST 3] Model Router Selection")
print("-" * 80)
from app.intelligence.ai.model_router.registry import ModelRegistry
from app.intelligence.ai.model_router.router import ModelRouter
from app.intelligence.ai.model_router.request_builder import request_for_chat

registry = ModelRegistry()
router = ModelRouter(registry=registry)
request = request_for_chat()
selections = router.selections(request, max_count=5)

print(f"✓ Selections available: {len(selections)}")
for i, sel in enumerate(selections, 1):
    print(f"  {i}. {sel.model.provider_id:15} | {sel.model.model_id:30} | score: {sel.score:.1f}")

bedrock_selection = next((s for s in selections if s.model.provider_id == "bedrock"), None)
if not bedrock_selection:
    print("❌ BEDROCK NOT IN SELECTIONS")
    sys.exit(1)

print(f"✓ Bedrock is in selections at position {selections.index(bedrock_selection) + 1}")

# TEST 4: Direct Provider Instantiation
print("\n[TEST 4] Provider Instantiation")
print("-" * 80)
try:
    from app.intelligence.ai.llm.bedrock_provider import BedrockProvider
    provider = BedrockProvider()
    print(f"✓ BedrockProvider instantiated successfully")
    print(f"✓ Client type: {type(provider.client).__name__}")
except Exception as e:
    print(f"❌ Failed to instantiate BedrockProvider: {type(e).__name__}: {e}")
    sys.exit(1)

# TEST 5: Generate with Provider
print("\n[TEST 5] Direct Provider Generation")
print("-" * 80)

async def test_provider_generation():
    try:
        response = await provider.generate(
            instructions="You are helpful.",
            input_text="Say 'Bedrock works' in 3 words max.",
            model=settings.bedrock_model,
            max_output_tokens=20
        )
        print(f"✓ Generation succeeded!")
        print(f"✓ Response: {response}")
        return True
    except Exception as e:
        print(f"❌ Generation failed: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return False

result = asyncio.run(test_provider_generation())
if not result:
    sys.exit(1)

# TEST 6: Router Generate
print("\n[TEST 6] Router Generate")
print("-" * 80)

async def test_router_generation():
    try:
        response = await router.generate(
            request,
            instructions="You are helpful.",
            input_text="Say 'Router works' in 3 words max.",
            max_output_tokens=20
        )
        print(f"✓ Router generation succeeded!")
        print(f"✓ Provider used: {response.provider_id}")
        print(f"✓ Model used: {response.model_id}")
        print(f"✓ Response: {response.content[:100]}")
        return True
    except Exception as e:
        print(f"❌ Router generation failed: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return False

result = asyncio.run(test_router_generation())

print("\n" + "=" * 80)
if result:
    print("✅✅✅ ALL TESTS PASSED - BEDROCK IS WORKING!")
    sys.exit(0)
else:
    print("❌ SOME TESTS FAILED")
    sys.exit(1)
