#!/usr/bin/env python3
"""
Deep diagnostic: Compare test vs actual app behavior.
Shows EXACTLY why test works but app doesn't.
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

print("=" * 80)
print("DEEP DIAGNOSTIC: TEST vs APP BEHAVIOR")
print("=" * 80)

# PART 1: Show all available models
print("\n[PART 1] ALL MODELS IN REGISTRY")
print("-" * 80)
from app.intelligence.ai.model_router.registry import configured_models

all_models = configured_models()
print(f"Total models: {len(all_models)}\n")
for m in all_models:
    status = "✓ ENABLED" if m.enabled else "✗ DISABLED"
    avail = "✓ AVAILABLE" if m.available else "✗ NOT AVAILABLE"
    print(f"{m.provider_id:15} {m.model_id:40} {status:15} {avail}")

# PART 2: Show disabled models
print("\n[PART 2] DISABLED MODELS CHECK")
print("-" * 80)
from app.core.config.settings import settings
disabled = {item.strip() for item in settings.llm_disabled_models_raw.split(",") if item.strip()}
print(f"Disabled models setting: {disabled}")
print(f"Number disabled: {len(disabled)}")
for model in all_models:
    if model.model_id in disabled:
        print(f"  ✗ {model.model_id} is DISABLED")

# PART 3: Router selections
print("\n[PART 3] ROUTER SELECTIONS")
print("-" * 80)
from app.intelligence.ai.model_router.registry import ModelRegistry
from app.intelligence.ai.model_router.router import ModelRouter
from app.intelligence.ai.model_router.request_builder import request_for_chat

registry = ModelRegistry()
router = ModelRouter(registry=registry)
request = request_for_chat()
selections = router.selections(request, max_count=10)

print(f"Selections count: {len(selections)}")
for i, sel in enumerate(selections, 1):
    print(f"  {i}. {sel.model.provider_id:15} {sel.model.model_id:40} score={sel.score:.1f}")

# PART 4: Check if selections is empty BEFORE reordering
print("\n[PART 4] CHECK BEFORE/AFTER REORDERING IN STREAM_TEXT")
print("-" * 80)
print(f"Selections before reorder: {len(selections)}")
print(f"Has Bedrock: {any(s.model.provider_id == 'bedrock' for s in selections)}")

# Simulate what stream_text does
if settings.llm_provider.strip().lower() == "bedrock":
    bedrock = [s for s in selections if s.model.provider_id == "bedrock"]
    others = [s for s in selections if s.model.provider_id != "bedrock"]
    selections_reordered = bedrock + others
    print(f"Bedrock models found for reorder: {len(bedrock)}")
    print(f"Selections after reorder: {len(selections_reordered)}")
    if selections_reordered:
        print(f"First provider after reorder: {selections_reordered[0].model.provider_id}")

# PART 5: Check provider factories
print("\n[PART 5] PROVIDER FACTORIES")
print("-" * 80)
print(f"Provider factories available: {list(router.provider_factories.keys())}")
for sel in selections[:3]:
    in_factories = sel.model.provider_id in router.provider_factories
    print(f"  {sel.model.provider_id:15} in factories: {in_factories}")

# PART 6: The ACTUAL issue
print("\n[PART 6] THE ISSUE")
print("-" * 80)
print("In stream_text(), after reordering, we loop through selections.")
print("But we CHECK: if selection.model.provider_id not in provider_factories: continue")
print()
print("This means if ANY provider is missing from factories, we skip it!")
print()
print("Let's check:")
for i, sel in enumerate(selections[:5], 1):
    in_factories = sel.model.provider_id in router.provider_factories
    symbol = "✓" if in_factories else "✗"
    print(f"  {i}. {sel.model.provider_id:15} in factories: {symbol}")
    if not in_factories:
        print(f"     ^ THIS GETS SKIPPED IN stream_text()!")

print("\n" + "=" * 80)
print("SUMMARY:")
print("=" * 80)
enabled_providers = set(m.provider_id for m in all_models if m.enabled and m.available)
print(f"Enabled & Available providers: {enabled_providers}")
print(f"Provider factories: {set(router.provider_factories.keys())}")
missing = enabled_providers - set(router.provider_factories.keys())
if missing:
    print(f"\n❌ MISSING FROM FACTORIES: {missing}")
else:
    print(f"\n✓ All enabled providers in factories")
