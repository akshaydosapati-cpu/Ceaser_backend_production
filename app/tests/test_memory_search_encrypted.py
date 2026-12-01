from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.database.base import Base
from app.models.memory import Memory
from app.models.user import User
from app.repositories.memory_repository import MemoryRepository
from app.services.memory_service import MemoryService


@pytest.fixture
def db_session():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)
    session = factory()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def test_memory_search_encrypted_content_matching(db_session):
    user = User(email="memory-searcher@example.com")
    db_session.add(user)
    db_session.commit()

    service = MemoryService(db_session)
    service.create(user.id, "project", "Building a quantum cryptography pipeline", {"tag": "security"})
    service.create(user.id, "fact", "Prefers mechanical keyboards with tactile switches", {"tag": "preferences"})

    # Verify content in DB is actually encrypted
    repo = MemoryRepository(db_session)
    raw_memories = db_session.query(Memory).filter_by(user_id=user.id).all()
    assert len(raw_memories) == 2
    for raw in raw_memories:
        assert raw.raw_content == "[encrypted]"
        assert raw.content_encrypted is not None

    # Search matches decrypted content case-insensitively
    matches = repo.search("quantum", user_id=user.id)
    assert len(matches) == 1
    assert matches[0].content == "Building a quantum cryptography pipeline"
    assert matches[0].extra_metadata["tag"] == "security"

    # Case-insensitive check
    matches_upper = repo.search("KEYBOARDS", user_id=user.id)
    assert len(matches_upper) == 1
    assert "mechanical keyboards" in matches_upper[0].content

    # Non-matching query returns empty list
    assert repo.search("nonexistent query", user_id=user.id) == []


def test_memory_search_user_isolation(db_session):
    user_a = User(email="user-a@example.com")
    user_b = User(email="user-b@example.com")
    db_session.add_all([user_a, user_b])
    db_session.commit()

    service = MemoryService(db_session)
    # Both users have memories mentioning "Project Falcon"
    service.create(user_a.id, "project", "User A confidential notes on Project Falcon", {})
    service.create(user_b.id, "project", "User B secret roadmap for Project Falcon", {})

    repo = MemoryRepository(db_session)

    # User A search must only return User A's memory
    results_a = repo.search("Falcon", user_id=user_a.id)
    assert len(results_a) == 1
    assert results_a[0].user_id == user_a.id
    assert "User A confidential" in results_a[0].content

    # User B search must only return User B's memory
    results_b = repo.search("Falcon", user_id=user_b.id)
    assert len(results_b) == 1
    assert results_b[0].user_id == user_b.id
    assert "User B secret" in results_b[0].content
