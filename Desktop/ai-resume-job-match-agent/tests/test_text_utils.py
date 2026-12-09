from app.text_utils import (
    extract_technical_keywords,
    normalize_text,
)


def test_normalize_text_handles_aliases():
    result = normalize_text("Postgres and Sklearn")

    assert "postgresql" in result
    assert "scikit-learn" in result


def test_extract_technical_keywords():
    text = (
        "Built a Python FastAPI API with Docker "
        "and PostgreSQL."
    )

    keywords = extract_technical_keywords(text)

    assert "python" in keywords
    assert "fastapi" in keywords
    assert "docker" in keywords
    assert "postgresql" in keywords