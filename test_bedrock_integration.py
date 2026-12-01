#!/usr/bin/env python3
"""
Test script to verify Bedrock integration locally.
Run: python test_bedrock_integration.py
"""

import asyncio
import sys
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent))

from app.core.config.settings import settings
from app.intelligence.ai.llm.bedrock_provider import BedrockProvider
from app.intelligence.ai.model_router.router import ModelRouter
from app.intelligence.ai.model_router.registry import ModelRegistry


async def test_bedrock_provider():
    """Test BedrockProvider directly."""
    print("\n" + "="*60)
    print("Testing BedrockProvider directly")
    print("="*60)

    # Check configuration
    print(f"\n✓ Bedrock Region: {settings.bedrock_region}")
    print(f"✓ Bedrock Model: {settings.bedrock_model}")
    print(f"✓ Bedrock Temperature: {settings.bedrock_temperature}")
    print(f"✓ Bedrock Max Tokens: {settings.bedrock_max_tokens}")
    print(f"✓ Bedrock Access Key Present: {bool(settings.bedrock_access_key_id)}")
    print(f"✓ Bedrock Secret Key Present: {bool(settings.bedrock_secret_access_key)}")
    print(f"✓ Bedrock Use Presigned URL: {settings.bedrock_use_presigned_url}")

    if not settings.bedrock_model:
        print("\n❌ ERROR: BEDROCK_MODEL not configured in .env")
        return False

    if not settings.bedrock_access_key_id and not settings.bedrock_use_presigned_url:
        print("\n❌ ERROR: Bedrock credentials not configured")
        return False

    try:
        provider = BedrockProvider()
        print("\n✅ BedrockProvider initialized successfully")

        # Test generate
        print("\n" + "-"*60)
        print("Testing generate() method...")
        print("-"*60)

        result = await provider.generate(
            instructions="You are a helpful assistant. Be concise.",
            input_text="What is 2+2?",
            max_output_tokens=100
        )

        print(f"\n✅ Generate successful!")
        print(f"Response: {result[:200]}...")

        await provider.aclose()
        return True

    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


async def test_model_router():
    """Test ModelRouter with Bedrock as primary."""
    print("\n" + "="*60)
    print("Testing ModelRouter with Bedrock")
    print("="*60)

    # Check settings
    print(f"\n✓ Primary LLM Provider (settings.llm_provider): {settings.llm_provider}")
    print(f"✓ Provider Order: {settings.llm_provider_order_raw}")

    try:
        registry = ModelRegistry()
        router = ModelRouter(registry=registry)

        print(f"\n✓ ModelRegistry initialized with {len(registry.enabled())} enabled models")

        # Show Bedrock model in registry
        bedrock_models = registry.by_provider("bedrock")
        if bedrock_models:
            print(f"\n✅ Bedrock models in registry:")
            for model in bedrock_models:
                print(f"   - {model.model_id} ({model.provider_model_name})")
                print(f"     Available: {model.available}, Enabled: {model.enabled}")
        else:
            print("\n⚠️  No Bedrock models found in registry")

        # Show all enabled models
        print(f"\n✓ All enabled models:")
        for model in registry.enabled():
            print(f"   - {model.model_id} ({model.provider_id})")

        await router.aclose()
        return True

    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


async def main():
    """Run all tests."""
    print("\n" + "="*60)
    print("CEASER Bedrock Integration Test")
    print("="*60)

    # Test 1: Provider test
    provider_ok = await test_bedrock_provider()

    # Test 2: Router test
    router_ok = await test_model_router()

    # Summary
    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)
    print(f"BedrockProvider: {'✅ PASS' if provider_ok else '❌ FAIL'}")
    print(f"ModelRouter: {'✅ PASS' if router_ok else '❌ FAIL'}")

    if provider_ok and router_ok:
        print("\n🎉 All tests passed! Bedrock is ready to use.")
        return 0
    else:
        print("\n⚠️  Some tests failed. Check errors above.")
        return 1


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code)
