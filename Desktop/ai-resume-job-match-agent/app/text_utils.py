import re


TECHNICAL_TERMS = {
    "python",
    "sql",
    "java",
    "fastapi",
    "flask",
    "django",
    "pandas",
    "numpy",
    "scikit-learn",
    "sklearn",
    "tensorflow",
    "pytorch",
    "langchain",
    "llamaindex",
    "ollama",
    "rag",
    "chromadb",
    "faiss",
    "postgresql",
    "mysql",
    "sqlite",
    "mongodb",
    "docker",
    "kubernetes",
    "linux",
    "git",
    "github",
    "rest",
    "api",
    "machine learning",
    "deep learning",
    "nlp",
    "transformers",
    "embeddings",
    "vector database",
    "pytest",
    "aws",
    "azure",
    "gcp",
    "mlops",
    "ci/cd",
    "data structures",
    "algorithms",
    "microservices",
    "redis",
    "celery",
    "streamlit",
    "gradio",
}


ALIASES = {
    "sklearn": "scikit-learn",
    "rest api": "rest",
    "restful": "rest",
    "postgres": "postgresql",
    "gen ai": "generative ai",
    "genai": "generative ai",
}


def normalize_text(text: str) -> str:
    normalized = text.lower()

    for alias, canonical in ALIASES.items():
        normalized = normalized.replace(alias, canonical)

    normalized = re.sub(r"[^a-z0-9+#./\s-]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized)

    return normalized.strip()


def term_present(term: str, normalized_text: str) -> bool:
    escaped = re.escape(term)
    pattern = rf"(?<![a-z0-9]){escaped}(?![a-z0-9])"
    return re.search(pattern, normalized_text) is not None


def extract_technical_keywords(text: str) -> list[str]:
    normalized = normalize_text(text)

    return sorted(
        term
        for term in TECHNICAL_TERMS
        if term_present(term, normalized)
    )