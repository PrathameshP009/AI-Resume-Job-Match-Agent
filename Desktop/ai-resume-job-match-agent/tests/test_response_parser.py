from app.ollama_client import parse_json_output


def test_parser_handles_json_fence():
    raw = """```json
{
  "overall_assessment": "Good foundation.",
  "improvements": [],
  "project_bullets": [],
  "interview_topics": []
}
```"""

    result = parse_json_output(raw)

    assert result["overall_assessment"] == "Good foundation."