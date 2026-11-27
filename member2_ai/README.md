# Member 2 AI — Multi-Agent Intelligence & Learning Intelligence

Phase 1 setup and reusable Google Gemini integration for the **Rapid Knowledge Internalization** hackathon project.

## Directory Layout

```text
member2_ai/
  agents/
    __init__.py
    gemini_service.py   # Reusable GeminiService using google-genai SDK
    schemas.py          # Pydantic schemas for chunks and extracted knowledge
  prompts/
    __init__.py         # Prompt templates (reserved for upcoming phases)
  orchestrator/
    __init__.py         # Multi-agent orchestration (reserved for upcoming phases)
  api/
    __init__.py         # Integration adapters (reserved for upcoming phases)
  tests/
    __init__.py
    test_gemini_service.py
  requirements.txt
  .env.example
  .gitignore
  README.md
```

## Setup

1. Install dependencies:
   ```bash
   pip install -r member2_ai/requirements.txt
   ```
2. Copy `.env.example` to `.env` inside `member2_ai/` (never commit `.env`):
   ```bash
   cp member2_ai/.env.example member2_ai/.env
   ```
3. Set `GEMINI_API_KEY` (and optionally `GEMINI_MODEL`, defaulting to `gemini-2.5-flash`).

## Key Features

- **Official Google Gen AI SDK** (`google-genai`) configured via `GEMINI_API_KEY` and `GEMINI_MODEL`.
- **Prompt/Content Separation**: `system_prompt` maps to `GenerateContentConfig.system_instruction` while `content` maps to `contents`.
- **Structured JSON & Pydantic Validation**: Enforces `response_mime_type="application/json"` with `response_schema` and validates parsed JSON into Pydantic models.
- **Resilient Error Handling**: Bounded exponential backoff retries for timeouts, rate limits (`429`), and transient server/network errors; fast failure on malformed JSON, schema violations, and non-retryable client errors.

## Running Unit Tests

Unit tests mock the Gemini client and do not require an API key:

```bash
pytest member2_ai/tests
```
