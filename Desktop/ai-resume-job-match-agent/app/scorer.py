from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.text_utils import extract_technical_keywords


@dataclass(frozen=True)
class ScoreResult:
    final_score: float
    similarity_score: float
    keyword_coverage_score: float
    strong_matches: list[str]
    missing_keywords: list[str]


def calculate_text_similarity(
    resume_text: str,
    job_description: str,
) -> float:
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
    )

    matrix = vectorizer.fit_transform(
        [resume_text, job_description]
    )

    similarity = cosine_similarity(
        matrix[0:1],
        matrix[1:2],
    )[0][0]

    return round(float(similarity) * 100, 2)


def calculate_match(
    resume_text: str,
    job_description: str,
) -> ScoreResult:
    similarity_score = calculate_text_similarity(
        resume_text,
        job_description,
    )

    resume_keywords = set(
        extract_technical_keywords(resume_text)
    )
    job_keywords = set(
        extract_technical_keywords(job_description)
    )

    strong_matches = sorted(resume_keywords & job_keywords)
    missing_keywords = sorted(job_keywords - resume_keywords)

    if job_keywords:
        keyword_coverage = (
            len(strong_matches) / len(job_keywords)
        ) * 100
    else:
        keyword_coverage = 0.0

    final_score = (
        similarity_score * 0.60
        + keyword_coverage * 0.40
    )

    return ScoreResult(
        final_score=round(final_score, 2),
        similarity_score=round(similarity_score, 2),
        keyword_coverage_score=round(keyword_coverage, 2),
        strong_matches=strong_matches,
        missing_keywords=missing_keywords,
    )