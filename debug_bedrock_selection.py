#!/usr/bin/env python3
"""
Debug why Bedrock isn't being selected
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from app.core.config.settings import settings
from app.intelligence.ai.model_router.router import ModelRouter
from app.intelligence.ai.model_router.models import ModelRequest, Workload

print("\n" + "="*70)
print("BEDROCK SELECTION DEBUG")
print("="*70)

# Create router
router = ModelRouter()

# Check what's in the registry
print("\n1. Models in registry:")
for model in router.registry.enabled():
    print(f"   {model.model_id:<40} | provider={model.provider_id:<10} | available={model.available} | enabled={model.enabled}")

# Simulate a chat request
print("\n2. Model selection for chat request:")
request = ModelRequest(
    request_id="debug-test",
    workload=Workload.NORMAL_CHAT,
    required_capabilities=frozenset(),
)

selections = router.selections(request, max_count=5)
print(f"\n   Top 5 selections:")
for i, sel in enumerate(selections, 1):
    print(f"   {i}. {sel.model.model_id:<40} | score={sel.score:<8.1f} | provider={sel.model.provider_id}")

# Check Bedrock specifically
print("\n3. Bedrock model details:")
bedrock_model = router.registry.get("bedrock-primary")
if bedrock_model:
    print(f"   Model ID: {bedrock_model.model_id}")
    print(f"   Provider: {bedrock_model.provider_id}")
    print(f"   Enabled: {bedrock_model.enabled}")
    print(f"   Available: {bedrock_model.available}")
    print(f"   Provider Model Name: {bedrock_model.provider_model_name}")
    print(f"   Priority: {bedrock_model.priority}")
    print(f"   Capabilities: {bedrock_model.capabilities}")

    # Check eligibility
    is_eligible = router._eligible(bedrock_model, request)
    print(f"   Is Eligible for request: {is_eligible}")

    if is_eligible:
        score = router._score(bedrock_model, request)
        print(f"   Calculated Score: {score}")
else:
    print("   ❌ Bedrock model NOT FOUND in registry")

print("\n" + "="*70 + "\n")
