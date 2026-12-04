#!/usr/bin/env python3
"""
Test script to verify user identity, company identity, and search grounding.
Run: python test_search_and_identity.py
"""

import sys
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent))

from fastapi.testclient import TestClient
from app.main import create_app
from app.core.database.session import get_db
from app.models.user import User
from app.models.profile import Profile
from app.core.security.dependencies import get_current_user

def test_identity_and_search():
    print("\n" + "="*60)
    print("Testing CEASER Identity, User Awareness & Research Grounding")
    print("="*60)

    app = create_app()
    client = TestClient(app)

    def override_get_current_user():
        db_gen = get_db()
        db = next(db_gen)
        try:
            user = db.query(User).filter(User.email.like("%akshay%")).first()
            if not user:
                user = User(id="test_akshay_founder_01", email="akshaydosapati.16@gmail.com")
                db.add(user)
                db.commit()
                db.refresh(user)
            return user
        finally:
            db.close()

    app.dependency_overrides[get_current_user] = override_get_current_user

    prompts = [
        "Who am I?",
        "What is my role in CEASER?",
        "Who founded CEASER?",
        "What are the latest AI developments today?"
    ]

    for prompt in prompts:
        print(f"\n--- Prompt: {prompt} ---")
        response = client.post("/ceaser/chat", json={"message": prompt, "source": "mobile_app"})
        print(f"Status: {response.status_code}")
        if response.status_code == 200:
            data = response.json()
            print(f"Response:\n{data.get('response')}")
        else:
            print(f"Error: {response.text}")

    print("\n✅ Identity & Grounding Tests Completed!")

if __name__ == "__main__":
    test_identity_and_search()
