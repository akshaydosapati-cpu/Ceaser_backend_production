#!/usr/bin/env python3
"""
Latency test script for the /ceaser/chat endpoint powered by AWS Bedrock.
Run: python test_chat_latency.py
"""

import sys
import time
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent))

from fastapi.testclient import TestClient
from app.main import create_app
from app.core.database.session import get_db
from app.models.user import User
from app.core.security.dependencies import get_current_user

def test_chat_latency():
    print("\n" + "="*60)
    print("Benchmarking /ceaser/chat Endpoint Latency (AWS Bedrock)")
    print("="*60)

    app = create_app()
    client = TestClient(app)

    def override_get_current_user():
        db_gen = get_db()
        db = next(db_gen)
        try:
            user = db.query(User).first()
            if not user:
                user = User(id="test_latency_user_123", email="latency_test@ceaser.ai")
                db.add(user)
                db.commit()
                db.refresh(user)
            return user
        finally:
            db.close()

    app.dependency_overrides[get_current_user] = override_get_current_user

    payload = {
        "message": "Give me a quick 10-word summary of artificial intelligence.",
        "source": "mobile_app"
    }

    print(f"\nSending test prompt to /ceaser/chat...")

    start_time = time.perf_counter()
    response = client.post("/ceaser/chat", json=payload)
    end_time = time.perf_counter()

    elapsed_ms = (end_time - start_time) * 1000.0

    print(f"\nStatus Code: {response.status_code}")
    print(f"Total Round-Trip Latency: {elapsed_ms:.2f} ms ({elapsed_ms / 1000.0:.2f} seconds)")

    if response.status_code == 200:
        data = response.json()
        print(f"\n✅ AI Response Received:")
        print(f"\"{data.get('response')}\"")
        print("\n🎉 Latency Benchmark Complete!")
        return True
    else:
        print(f"\n❌ Latency Test Failed:")
        print(response.text)
        return False

if __name__ == "__main__":
    success = test_chat_latency()
    sys.exit(0 if success else 1)
