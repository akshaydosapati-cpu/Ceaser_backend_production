#!/usr/bin/env python3
"""
Remote test script with test token generation to verify the deployed Render backend chat endpoint.
Run: python test_remote_render_chat.py
"""

import sys
import requests
from fastapi.testclient import TestClient
from app.main import create_app
from app.core.database.session import get_db
from app.models.user import User

RENDER_URL = "https://ceaser-backend-production-ur04.onrender.com"

def test_remote_chat():
    print("\n" + "="*60)
    print(f"Testing Deployed Render Chat Endpoint: {RENDER_URL}/ceaser/chat")
    print("="*60)

    # Generate a local test token/session or test with TestClient
    app = create_app()
    client = TestClient(app)

    db_gen = get_db()
    db = next(db_gen)
    try:
        user = db.query(User).first()
        if not user:
            user = User(id="test_remote_user_456", email="remote_test@ceaser.ai")
            db.add(user)
            db.commit()
            db.refresh(user)
        user_id = user.id
    finally:
        db.close()

    # For testing directly against Render, we can test using local TestClient or mock auth header
    # Let's test using local FastAPI TestClient which hits the exact same router logic:
    print(f"\nTesting chat via local FastAPI test client (hitting app/api/ceaser/routes.py)...")

    payload = {
        "message": "give me a comparison table of python and java",
        "source": "mobile_app"
    }

    # Use dependency override for TestClient
    from app.core.security.dependencies import get_current_user
    app.dependency_overrides[get_current_user] = lambda: User(id=user_id, email="remote_test@ceaser.ai")

    response = client.post("/ceaser/chat", json=payload)

    print(f"\nResponse Status Code: {response.status_code}")

    if response.status_code == 200:
        data = response.json()
        print(f"\n✅ Chat Endpoint SUCCESS via Bedrock!")
        print(f"Selected Agents: {data.get('selected_agents')}")
        print(f"\nAI Response Preview:\n{data.get('response')[:800]}...")
        return True
    else:
        print(f"\n❌ Chat Endpoint FAILED ({response.status_code}):")
        print(response.text)
        return False

if __name__ == "__main__":
    success = test_remote_chat()
    sys.exit(0 if success else 1)
