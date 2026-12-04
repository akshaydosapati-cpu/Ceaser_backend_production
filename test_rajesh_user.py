#!/usr/init/env python3
"""
Test script to verify dynamic user awareness for non-founder users (e.g., Rajesh).
Run: python test_rajesh_user.py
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

def test_rajesh():
    print("\n" + "="*60)
    print("Testing Dynamic User Awareness for 'Rajesh'")
    print("="*60)

    app = create_app()
    client = TestClient(app)

    db_gen = get_db()
    db = next(db_gen)
    try:
        user = db.query(User).filter(User.email.like("%rajesh%")).first()
        if not user:
            user = User(id="test_rajesh_user_999", email="rajesh@gmail.com")
            db.add(user)
            db.commit()
            db.refresh(user)
            profile = Profile(user_id=user.id, display_name="Rajesh Kumar")
            db.add(profile)
            db.commit()
        user_id = user.id
    finally:
        db.close()

    def override_get_current_user():
        db_gen = get_db()
        db = next(db_gen)
        try:
            return db.query(User).filter(User.id == user_id).first()
        finally:
            db.close()

    app.dependency_overrides[get_current_user] = override_get_current_user

    prompts = [
        "Who am I?",
        "What is my role?",
        "Who founded CEASER?"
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

    print("\n✅ Rajesh User Awareness Test Completed!")

if __name__ == "__main__":
    test_rajesh()
