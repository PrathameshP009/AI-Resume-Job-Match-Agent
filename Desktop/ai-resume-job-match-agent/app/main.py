from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from app.config import get_settings
from app.ollama_client import OllamaClient, OllamaError
from app.resume_agent import ResumeMatchAgent
from app.schemas import AnalyzeRequest, AnalyzeResponse
from app.scorer import calculate_match


settings = get_settings()
ollama_client = OllamaClient()
resume_agent = ResumeMatchAgent(ollama_client)


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not await ollama_client.health_check():
        print("Warning: Ollama is not reachable.")

    yield


app = FastAPI(
    title="AI Resume Analyzer and Job Match Agent",
    description=(
        "Truthful resume-job matching with deterministic scoring "
        "and qwen2.5-coder:7b feedback."
    ),
    version="2.0.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "ollama_available": await ollama_client.health_check(),
        "model_available": (
            await ollama_client.model_available()
            if await ollama_client.health_check()
            else False
        ),
        "model": settings.ollama_model,
    }


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze_resume(
    payload: AnalyzeRequest,
) -> AnalyzeResponse:
    scores = calculate_match(
        resume_text=payload.resume_text,
        job_description=payload.job_description,
    )

    try:
        feedback = await resume_agent.analyze(
            resume_text=payload.resume_text,
            job_description=payload.job_description,
            scores=scores,
        )
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Resume analysis failed: {exc}",
        ) from exc

    return AnalyzeResponse(
        match_score=scores.final_score,
        text_similarity_score=scores.similarity_score,
        keyword_coverage_score=scores.keyword_coverage_score,
        keyword_result={
            "strong_matches": scores.strong_matches,
            "missing_keywords": scores.missing_keywords,
        },
        feedback=feedback,
        model=settings.ollama_model,
    )