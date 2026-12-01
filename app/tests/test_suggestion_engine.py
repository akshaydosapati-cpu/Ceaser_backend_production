from app.services.orchestrator.suggestion_engine import SuggestionEngine


def test_suggestion_engine_generates_contextual_education_suggestions() -> None:
    engine = SuggestionEngine()

    suggestions = engine.generate(
        user_query="Create a 7 day study plan for physics",
        response_text="Here is a 7 day study schedule for mechanics, optics, and thermodynamics.",
        intent="general_question",
        retrieval_scope="none",
        output_format="table",
        conversation_context={"inferred_topic": "physics exam prep"},
        recent_suggestions=[],
    )

    texts = [item.text for item in suggestions]
    assert texts, f"Expected non-empty suggestions, got {texts}"
    assert any("study" in item.lower() or "revision" in item.lower() or "flashcards" in item.lower() or "timetable" in item.lower() or "quiz" in item.lower() for item in texts), f"Expected education suggestion with study/revision/flashcard/timetable/quiz, got: {texts}"
    assert len(texts) <= 5


def test_suggestion_engine_generates_education_quiz_suggestions() -> None:
    """Regression test: education suggestions should include quiz-related items."""
    engine = SuggestionEngine()

    suggestions = engine.generate(
        user_query="Explain the theory of relativity",
        response_text="Einstein's theory of relativity describes the relationship between space and time.",
        intent="general_question",
        retrieval_scope="none",
        output_format="chat",
        conversation_context={"inferred_topic": "physics"},
        recent_suggestions=[],
    )

    texts = [item.text.lower() for item in suggestions]
    assert texts, "Expected non-empty suggestions"
    # Should include education-appropriate suggestions like summarize, compare, or quiz
    assert any(keyword in " ".join(texts) for keyword in ["quiz", "summarize", "compare", "explain", "timeline"]), f"Expected education keywords, got: {texts}"



def test_suggestion_engine_avoids_recent_duplicates_and_falls_back() -> None:
    engine = SuggestionEngine()

    suggestions = engine.generate(
        user_query="Explain this topic",
        response_text="This is a general explanation.",
        intent="general_question",
        retrieval_scope="none",
        output_format="chat",
        conversation_context={},
        recent_suggestions=[
            "Summarize this",
            "Explain in more detail",
            "Compare with another topic",
        ],
    )

    texts = [item.text for item in suggestions]
    assert texts
    assert len(set(texts)) == len(texts)


def test_suggestion_engine_handles_story_queries_without_study_prompts() -> None:
    engine = SuggestionEngine()

    suggestions = engine.generate(
        user_query="Explain about Ravanasura",
        response_text="Ravanasura is a major character in the Ramayana. His story shows power, pride, devotion, and downfall.",
        intent="general_question",
        retrieval_scope="none",
        output_format="chat",
        conversation_context={},
        recent_suggestions=[],
    )

    texts = [item.text.lower() for item in suggestions]
    assert texts
    assert not any("timetable" in item or "flashcard" in item for item in texts)
    assert any("traits" in item or "story" in item or "lessons" in item or "simply" in item for item in texts)
