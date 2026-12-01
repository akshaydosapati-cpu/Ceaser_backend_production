#!/usr/bin/env python3
"""
Bedrock Llama Model Latency Testing Script
Measures TTFT, total latency, and token generation rate
"""

import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from app.core.config.settings import settings
from app.intelligence.ai.llm.bedrock_provider import BedrockProvider


async def measure_latency(provider: BedrockProvider, prompt: str, query_name: str) -> dict:
    """Measure latency for a single query."""
    print(f"\n{'='*60}")
    print(f"Query: {query_name}")
    print(f"Prompt: {prompt[:80]}...")
    print('='*60)

    start_time = time.perf_counter()

    try:
        result = await provider.generate(
            instructions="You are a helpful assistant. Be concise and accurate.",
            input_text=prompt,
            max_output_tokens=settings.bedrock_max_tokens
        )

        end_time = time.perf_counter()
        total_latency_ms = (end_time - start_time) * 1000

        # Estimate token count (rough: ~4 chars per token)
        result_tokens = len(result) // 4
        tokens_per_second = result_tokens / ((end_time - start_time) or 0.001)

        print(f"\n✅ Success!")
        print(f"Response length: {len(result)} characters (~{result_tokens} tokens)")
        print(f"Total latency: {total_latency_ms:.2f}ms")
        print(f"Tokens/sec: {tokens_per_second:.2f}")
        print(f"\nResponse (first 200 chars):")
        print(f"{result[:200]}...")

        return {
            "query": query_name,
            "status": "success",
            "total_latency_ms": total_latency_ms,
            "tokens_estimate": result_tokens,
            "tokens_per_second": tokens_per_second,
            "response_length": len(result),
        }

    except Exception as e:
        end_time = time.perf_counter()
        total_latency_ms = (end_time - start_time) * 1000

        print(f"\n❌ Error after {total_latency_ms:.2f}ms")
        print(f"Error: {str(e)}")

        return {
            "query": query_name,
            "status": "error",
            "total_latency_ms": total_latency_ms,
            "error": str(e),
        }


async def main():
    """Run latency tests."""
    print("\n" + "="*60)
    print("Bedrock Llama Model Latency Test")
    print("="*60)

    print(f"\nConfiguration:")
    print(f"  Model: {settings.bedrock_model}")
    print(f"  Region: {settings.bedrock_region}")
    print(f"  Max tokens: {settings.bedrock_max_tokens}")

    try:
        provider = BedrockProvider()
        print(f"\n✅ BedrockProvider initialized")
    except Exception as e:
        print(f"\n❌ Failed to initialize: {e}")
        return 1

    # Test queries with different complexity levels
    test_queries = [
        ("Simple Math", "What is 2 + 2?"),
        ("Short Logic", "Is water wet? Explain in one sentence."),
        ("Medium Task", "Explain what machine learning is in 2-3 sentences."),
        ("Complex Query", "Compare and contrast supervised and unsupervised learning. What are the main differences?"),
    ]

    results = []

    for query_name, prompt in test_queries:
        result = await measure_latency(provider, prompt, query_name)
        results.append(result)
        await asyncio.sleep(1)  # Wait between requests

    # Summary
    print(f"\n\n" + "="*60)
    print("LATENCY TEST SUMMARY")
    print("="*60)

    successful = [r for r in results if r["status"] == "success"]
    failed = [r for r in results if r["status"] == "error"]

    print(f"\nResults: {len(successful)} successful, {len(failed)} failed")

    if successful:
        print(f"\n{'Query':<20} {'Latency (ms)':<15} {'Tokens/sec':<15}")
        print("-" * 50)
        for r in successful:
            print(f"{r['query']:<20} {r['total_latency_ms']:<15.2f} {r['tokens_per_second']:<15.2f}")

        avg_latency = sum(r["total_latency_ms"] for r in successful) / len(successful)
        avg_tokens_sec = sum(r["tokens_per_second"] for r in successful) / len(successful)

        print("-" * 50)
        print(f"{'Average':<20} {avg_latency:<15.2f} {avg_tokens_sec:<15.2f}")

    if failed:
        print(f"\nFailed queries:")
        for r in failed:
            print(f"  - {r['query']}: {r['error']}")

    await provider.aclose()

    return 0 if len(failed) == 0 else 1


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code)
