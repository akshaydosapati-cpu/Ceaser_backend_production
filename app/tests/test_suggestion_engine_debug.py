"""Diagnostic test to trace suggestion engine execution."""
from app.services.orchestrator.suggestion_engine import SuggestionEngine


def test_suggestion_engine_debug_education():
    """Trace exact execution for education suggestions test."""
    engine = SuggestionEngine()

    user_query = "Create a 7 day study plan for physics"
    response_text = "Here is a 7 day study schedule for mechanics, optics, and thermodynamics."

    print(f"\n=== DIAGNOSTIC TEST ===")
    print(f"User query: {user_query}")
    print(f"Response: {response_text}")

    # Step 1: Detect category
    category = engine._detect_category(
        user_query=user_query,
        response_text=response_text,
        intent="general_question",
        retrieval_scope="none",
        output_format="table",
        intent_domain=None,
        intent_subdomain=None,
    )
    print(f"\n1. Category detected: {category}")

    # Step 2: Check if story
    is_story = engine._is_story_or_narrative(user_query, response_text)
    print(f"2. Is story or narrative: {is_story}")

    # Step 3: Generate with AI
    generated, provider_error = engine._generate_with_ai(
        category=category,
        user_query=user_query,
        response_text=response_text,
        intent="general_question",
        retrieval_scope="none",
        output_format="table",
        intent_domain=None,
        intent_subdomain=None,
        conversation_context={"inferred_topic": "physics exam prep"},
        max_items=5,
    )
    print(f"3. AI generation:")
    print(f"   - Returned {len(generated)} suggestions")
    print(f"   - Provider error: {provider_error}")
    for i, sugg in enumerate(generated):
        print(f"     [{i}] {sugg.text} (action={sugg.action_type}, category={sugg.category})")

    # Step 4: Validate suggestions
    filtered, rejected = engine._validate_suggestions(
        generated,
        user_query=user_query,
        response_text=response_text,
        category=category,
        recent_suggestions=[],
        max_items=5,
    )
    print(f"4. Validation:")
    print(f"   - Accepted: {len(filtered)}")
    for i, sugg in enumerate(filtered):
        print(f"     [{i}] {sugg.text}")
    print(f"   - Rejected: {len(rejected)}")
    for i, rej in enumerate(rejected):
        print(f"     [{i}] {rej['text']} - Reason: {rej['reason']}")

    # Step 5: Fallback if needed
    if not filtered:
        print(f"5. Triggering fallback...")
        fallback = engine._intent_fallback(
            category=category,
            user_query=user_query,
            response_text=response_text,
            recent_suggestions=[],
            max_items=5,
        )
        print(f"   - Fallback returned {len(fallback)} suggestions:")
        for i, sugg in enumerate(fallback):
            print(f"     [{i}] {sugg.text} (action={sugg.action_type})")
    else:
        print(f"5. Fallback not needed (filtered has suggestions)")

    # Step 6: Full generation
    suggestions = engine.generate(
        user_query=user_query,
        response_text=response_text,
        intent="general_question",
        retrieval_scope="none",
        output_format="table",
        conversation_context={"inferred_topic": "physics exam prep"},
        recent_suggestions=[],
    )
    print(f"6. Final result: {len(suggestions)} suggestions")
    for i, sugg in enumerate(suggestions):
        print(f"   [{i}] {sugg.text}")

    print(f"\n7. Trace metadata:")
    print(f"   {engine.last_trace}")

    # Test assertions
    texts = [item.text for item in suggestions]
    print(f"\n8. Test assertions:")
    print(f"   - texts non-empty: {bool(texts)}")
    print(f"   - Has study/revision/flashcard: {any('study' in item.lower() or 'revision' in item.lower() or 'flashcards' in item.lower() for item in texts)}")
    print(f"   - Length <= 5: {len(texts) <= 5}")

    assert texts, "Expected non-empty suggestions"
    assert any("study" in item.lower() or "revision" in item.lower() or "flashcards" in item.lower() for item in texts), f"Expected study/revision/flashcard suggestion, got: {texts}"
    assert len(texts) <= 5


if __name__ == "__main__":
    test_suggestion_engine_debug_education()
