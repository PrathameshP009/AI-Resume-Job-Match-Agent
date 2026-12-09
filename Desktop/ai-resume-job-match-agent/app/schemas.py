from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    resume_text: str = Field(..., min_length=100, max_length=20_000)
    job_description: str = Field(..., min_length=100, max_length=20_000)


class KeywordResult(BaseModel):
    strong_matches: list[str]
    missing_keywords: list[str]


class ResumeFeedback(BaseModel):
    overall_assessment: str
    improvements: list[str]
    project_bullets: list[str]
    interview_topics: list[str]


class AnalyzeResponse(BaseModel):
    match_score: float
    text_similarity_score: float
    keyword_coverage_score: float
    keyword_result: KeywordResult
    feedback: ResumeFeedback
    model: str