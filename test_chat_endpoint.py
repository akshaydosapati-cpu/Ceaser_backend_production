#!/usr/bin/env python3
"""
Test script to verify the /ceaser/chat endpoint using FastAPI TestClient and Bedrock.
Run: python test_chat_endpoint.py
"""

import sys
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent))

from fastapi.testclient import TestClient
from app.main import create_app
from app.core.database.session import get_db
from app.models.user import User
from app.core.security.dependencies import get_current_user

def test_chat():
    print("\n" + "="*60)
    print("Testing /ceaser/chat API endpoint with Bedrock")
    print("="*60)

    app = create_app()

    # Create test client
    client = TestClient(app)

    # Mock authenticated user dependency to bypass Supabase auth during local test
    def override_get_current_user():
        db_gen = get_db()
        db = next(db_gen)
        try:
            user = db.query(User).first()
            if not user:
                # Create a mock user if none exists in local DB
                user = User(id="test_user_mobile_123", email="mobile_test@ceaser.ai")
                db.add(user)
                db.commit()
                db.refresh(user)
            return user
        finally:
            db.close()

    app.dependency_overrides[get_current_user] = override_get_current_user

    payload = {
        "message": "Hello CEASER, explain what you are in one short sentence.",
        "source": "mobile_app"
    }

    print(f"\nSending POST /ceaser/chat with payload: {payload}")

    response = client.post("/ceaser/chat", json=payload)

    print(f"\nResponse Status Code: {response.status_code}")

    if response.status_code == 200:
        data = response.json()
        print(f"\n✅ Chat Endpoint SUCCESS!")
        print(f"AI Response: {data.get('response')}")
        print(f"Selected Agents: {data.get('selected_agents')}")
        return True
    else:
        print(f"\n❌ Chat Endpoint FAILED:")
        print(response.text)
        return False

if __name__ == "__main__":
    success = test_chat()
    sys.exit(0 if success else 1)
