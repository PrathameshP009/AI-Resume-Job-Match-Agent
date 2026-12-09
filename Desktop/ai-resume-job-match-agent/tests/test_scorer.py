from app.scorer import (
    calculate_match,
    calculate_text_similarity,
)


def test_text_similarity_range():
    score = calculate_text_similarity(
        "Python FastAPI machine learning developer",
        "Python FastAPI machine learning engineer",
    )

    assert 0 <= score <= 100


def test_match_finds_missing_skill():
    result = calculate_match(
        "Python FastAPI Docker",
        "Python FastAPI Docker PostgreSQL",
    )

    assert "python" in result.strong_matches
    assert "postgresql" in result.missing_keywords
    assert 0 <= result.final_score <= 100