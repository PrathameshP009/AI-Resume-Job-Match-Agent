import json
import re
from typing import Any

import httpx

from app.config import get_settings


class OllamaError(RuntimeError):
    """Raised when local model inference fails."""


class OllamaClient:
    def __init__(self) -> None:
        settings = get_settings()
        self.base_url = settings.ollama_base_url.rstrip("/")
        self.model = settings.ollama_model

    async def health_check(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(f"{self.base_url}/api/tags")
                response.raise_for_status()
            return True
        except httpx.HTTPError:
            return False

    async def model_available(self) -> bool:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(f"{self.base_url}/api/tags")
            response.raise_for_status()
            models = response.json().get("models", [])

        names = {model.get("name", "") for model in models}
        return self.model in names

    async def generate_json(self, prompt: str) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0.1,
                "num_ctx": 8192,
                "num_predict": 1200,
            },
        }

        try:
            async with httpx.AsyncClient(timeout=300.0) as client:
                response = await client.post(
                    f"{self.base_url}/api/generate",
                    json=payload,
                )
                response.raise_for_status()
        except httpx.HTTPError as exc:
            raise OllamaError(
                f"Ollama generation failed: {exc}"
            ) from exc

        raw_output = response.json().get("response", "").strip()

        if not raw_output:
            raise OllamaError("The model returned an empty response.")

        return parse_json_output(raw_output)


def parse_json_output(raw_output: str) -> dict[str, Any]:
    cleaned = raw_output.strip()
    cleaned = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise OllamaError(
            "The model did not return valid JSON."
        ) from exc

    if not isinstance(parsed, dict):
        raise OllamaError("The model response must be a JSON object.")

    return parsed