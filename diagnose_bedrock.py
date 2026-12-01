#!/usr/bin/env python3
"""
Diagnose Bedrock availability issues
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from app.core.config.settings import settings

print("\n" + "="*60)
print("BEDROCK AVAILABILITY DIAGNOSTIC")
print("="*60)

print("\n1. Configuration Check:")
print(f"   BEDROCK_REGION: {settings.bedrock_region}")
print(f"   BEDROCK_MODEL: {settings.bedrock_model}")
print(f"   BEDROCK_ACCESS_KEY_ID: {'*' * 10 if settings.bedrock_access_key_id else 'NOT SET'}")
print(f"   BEDROCK_SECRET_ACCESS_KEY: {'*' * 10 if settings.bedrock_secret_access_key else 'NOT SET'}")
print(f"   BEDROCK_SESSION_TOKEN: {'SET' if settings.bedrock_session_token else 'NOT SET'}")
print(f"   BEDROCK_USE_PRESIGNED_URL: {settings.bedrock_use_presigned_url}")

print("\n2. Model Registration Check:")
from app.intelligence.ai.model_router.registry import configured_models

models = configured_models()
bedrock_models = [m for m in models if 'bedrock' in m.provider_id]

if bedrock_models:
    for model in bedrock_models:
        print(f"\n   Model ID: {model.model_id}")
        print(f"   Provider Model Name: {model.provider_model_name}")
        print(f"   Enabled: {model.enabled}")
        print(f"   Available: {model.available}")
        print(f"   Capabilities: {model.capabilities}")
else:
    print("   ❌ NO BEDROCK MODELS FOUND IN REGISTRY")

print("\n3. Availability Checks:")
print(f"   bedrock_model set: {bool(settings.bedrock_model)}")
print(f"   bedrock_access_key_id set: {bool(settings.bedrock_access_key_id)}")
print(f"   bedrock_secret_access_key set: {bool(settings.bedrock_secret_access_key)}")
print(f"   bedrock_use_presigned_url: {settings.bedrock_use_presigned_url}")

availability = bool(settings.bedrock_model) and (bool(settings.bedrock_access_key_id) or bool(settings.bedrock_use_presigned_url))
print(f"\n   ➜ Overall Availability: {availability}")

if not availability:
    print("\n   ❌ REASON: Bedrock is UNAVAILABLE because:")
    if not settings.bedrock_model:
        print("      - BEDROCK_MODEL is not set")
    if not settings.bedrock_access_key_id and not settings.bedrock_use_presigned_url:
        print("      - Neither AWS credentials nor presigned URL are configured")

print("\n4. Provider Factory Check:")
from app.intelligence.ai.model_router.router import ModelRouter

router = ModelRouter()
print(f"   Available provider factories: {list(router.provider_factories.keys())}")

if 'bedrock' in router.provider_factories:
    print(f"   ✅ BedrockProvider registered in factories")
else:
    print(f"   ❌ BedrockProvider NOT registered in factories")

print("\n5. Model Router Selection Test:")
from app.intelligence.ai.model_router.models import ModelRequest, Workload

request = ModelRequest(
    request_id="diagnostic-test",
    workload=Workload.NORMAL_CHAT,
    required_capabilities=frozenset(),
)

selections = router.selections(request, max_count=3)
print(f"   Top 3 selected models:")
for i, selection in enumerate(selections, 1):
    print(f"   {i}. {selection.model.model_id} ({selection.model.provider_id}) - Score: {selection.score}")

print("\n" + "="*60)

if bedrock_models and bedrock_models[0].available:
    print("✅ BEDROCK IS AVAILABLE - Ready to use")
else:
    print("❌ BEDROCK IS UNAVAILABLE - Fix the issues above")

print("="*60 + "\n")
