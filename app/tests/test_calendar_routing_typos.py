from __future__ import annotations

from app.services.orchestrator.knowledge_router import (
    KnowledgeRoute,
    KnowledgeRouter,
    is_explicit_calendar_request,
)
from app.services.orchestrator.orchestrator import CeaserOrchestrator


def test_calendar_typo_routes_to_direct_calendar_path() -> None:
    decision = KnowledgeRouter().classify(
        message="can you check my calender",
        has_attached_files=False,
        is_follow_up=False,
    )
    assert decision.route is KnowledgeRoute.CALENDAR


def test_google_calendar_typo_routes_to_direct_calendar_path() -> None:
    decision = KnowledgeRouter().classify(
        message="can you check my google calender",
        has_attached_files=False,
        is_follow_up=False,
    )
    assert decision.route is KnowledgeRoute.CALENDAR


def test_correct_calendar_spelling_still_routes() -> None:
    decision = KnowledgeRouter().classify(
        message="can you check my calendar",
        has_attached_files=False,
        is_follow_up=False,
    )
    assert decision.route is KnowledgeRoute.CALENDAR


def test_planning_language_without_calendar_reference_stays_general() -> None:
    decision = KnowledgeRouter().classify(
        message="help me plan a productive schedule for next week",
        has_attached_files=False,
        is_follow_up=False,
    )
    assert decision.route is KnowledgeRoute.GENERAL
    assert is_explicit_calendar_request("help me plan a productive schedule for next week") is False


def test_orchestrator_explicit_matcher_shares_typo_support() -> None:
    orchestrator = CeaserOrchestrator.__new__(CeaserOrchestrator)
    assert orchestrator._is_explicit_google_calendar_request("can you check my calender") is True
    assert orchestrator._is_explicit_google_calendar_request("can you check my calendar") is True
    assert orchestrator._is_explicit_google_calendar_request("what is photosynthesis") is False
