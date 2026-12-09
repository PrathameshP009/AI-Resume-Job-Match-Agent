from app.ollama_client import OllamaClient
from app.schemas import ResumeFeedback
from app.scorer import ScoreResult


class ResumeMatchAgent:
    def __init__(self, ollama_client: OllamaClient) -> None:
        self.ollama_client = ollama_client

    @staticmethod
    def build_prompt(
        resume_text: str,
        job_description: str,
        scores: ScoreResult,
    ) -> str:
        missing = ", ".join(scores.missing_keywords) or "None"
        matches = ", ".join(scores.strong_matches) or "None"

        return f"""
Act as a strict AI/ML engineering resume reviewer.

The candidate must remain completely truthful. Never invent:
- employment
- production deployments
- users
- accuracy values
- performance improvements
- certifications
- technologies not present in the resume

Deterministic analysis:
Final match score: {scores.final_score}
Text similarity: {scores.similarity_score}
Keyword coverage: {scores.keyword_coverage_score}
Matched technical terms: {matches}
Missing job terms: {missing}

Resume:
<resume>
{resume_text}
</resume>

Job description:
<job_description>
{job_description}
</job_description>

Return exactly one JSON object with this structure:
{{
  "overall_assessment": "Two or three direct sentences.",
  "improvements": [
    "Exactly five truthful and specific improvements."
  ],
  "project_bullets": [
    "Exactly three honest project bullets based only on existing work."
  ],
  "interview_topics": [
    "Exactly five technical topics the candidate should prepare."
  ]
}}

Project bullets must not contain unverified numbers or claims.
Do not include markdown outside the JSON.
""".strip()

    async def analyze(
        self,
        resume_text: str,
        job_description: str,
        scores: ScoreResult,
    ) -> ResumeFeedback:
        prompt = self.build_prompt(
            resume_text,
            job_description,
            scores,
        )

        result = await self.ollama_client.generate_json(prompt)

        return ResumeFeedback.model_validate(result)