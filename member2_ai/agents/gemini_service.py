"""Reusable Google Gemini SDK service with structured JSON output and retries."""

from __future__ import annotations

import json
import logging
import os
import random
import time
from typing import Any, Callable, Optional, TypeVar

import httpx2
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

TModel = TypeVar("TModel", bound=BaseModel)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash"
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BASE_DELAY = 1.0
DEFAULT_RETRY_MAX_DELAY = 16.0

_RETRYABLE_HTTP_CODES = {408, 429, 500, 502, 503, 504}
_TIMEOUT_HTTP_CODES = {408, 504}


class GeminiServiceError(Exception):
    """Base exception for all GeminiService errors."""


class GeminiConfigurationError(GeminiServiceError, ValueError):
    """Raised when required Gemini configuration or environment variables are invalid."""


class GeminiAPIError(GeminiServiceError):
    """Raised when the Gemini API returns an error or transport failure."""

    def __init__(self, message: str, *, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class GeminiRateLimitError(GeminiAPIError):
    """Raised when Gemini API rate limits (HTTP 429) persist past retries."""


class GeminiTimeoutError(GeminiAPIError, TimeoutError):
    """Raised when a Gemini API request times out past retries."""


class GeminiMalformedResponseError(GeminiServiceError):
    """Raised when Gemini returns empty or syntactically invalid JSON."""


class GeminiValidationError(GeminiServiceError):
    """Raised when parsed JSON fails Pydantic schema validation."""


def _parse_env_float(name: str, default: float, *, minimum: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise GeminiConfigurationError(f"{name} must be a valid number, got {raw!r}.") from exc
    if value < minimum:
        raise GeminiConfigurationError(f"{name} must be >= {minimum}, got {value}.")
    return value


def _parse_env_int(name: str, default: int, *, minimum: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise GeminiConfigurationError(f"{name} must be a valid integer, got {raw!r}.") from exc
    if value < minimum:
        raise GeminiConfigurationError(f"{name} must be >= {minimum}, got {value}.")
    return value


def _is_timeout_error(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, httpx2.TimeoutException)):
        return True
    status_code = _http_status_code(exc)
    if status_code in _TIMEOUT_HTTP_CODES:
        return True
    if isinstance(exc, genai_errors.APIError):
        return (exc.status or "").upper() == "DEADLINE_EXCEEDED"
    return False


def _is_rate_limit_error(exc: Exception) -> bool:
    if _http_status_code(exc) == 429:
        return True
    if isinstance(exc, genai_errors.APIError):
        return exc.code == 429 or (exc.status or "").upper() == "RESOURCE_EXHAUSTED"
    return False


def _http_status_code(exc: Exception) -> Optional[int]:
    """Read status from either legacy SDK errors or Interactions SDK errors."""
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code
    status_code = getattr(exc, "status_code", None)
    return status_code if isinstance(status_code, int) else None


def _is_retryable_error(exc: Exception) -> bool:
    if _is_timeout_error(exc) or _is_rate_limit_error(exc):
        return True
    if isinstance(exc, (httpx2.TransportError, ConnectionError)):
        return True
    if _http_status_code(exc) in _RETRYABLE_HTTP_CODES:
        return True
    if isinstance(exc, genai_errors.APIError):
        return exc.code in _RETRYABLE_HTTP_CODES or isinstance(exc, genai_errors.ServerError)
    return False


class GeminiService:
    """Thread-safe reusable wrapper around the official Google Gen AI Python SDK.

    Keeps system prompts separate from input content, enforces structured JSON
    output validated against Pydantic models, and applies bounded exponential
    backoff retries for transient failures.
    """

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
        max_retries: Optional[int] = None,
        retry_base_delay: Optional[float] = None,
        retry_max_delay: Optional[float] = None,
        retry_jitter: float = 0.0,
        client: Optional[genai.Client] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
        load_env: bool = True,
    ) -> None:
        """Initialize the GeminiService from explicit args or environment variables."""
        if load_env:
            load_dotenv(override=False)

        self.model = self._resolve_model(model)
        self.timeout_seconds = (
            timeout_seconds
            if timeout_seconds is not None
            else _parse_env_float("GEMINI_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS, minimum=0.1)
        )
        self.max_retries = (
            max_retries
            if max_retries is not None
            else _parse_env_int("GEMINI_MAX_RETRIES", DEFAULT_MAX_RETRIES, minimum=0)
        )
        self.retry_base_delay = (
            retry_base_delay
            if retry_base_delay is not None
            else _parse_env_float("GEMINI_RETRY_BASE_DELAY", DEFAULT_RETRY_BASE_DELAY, minimum=0.0)
        )
        self.retry_max_delay = (
            retry_max_delay
            if retry_max_delay is not None
            else _parse_env_float("GEMINI_RETRY_MAX_DELAY", DEFAULT_RETRY_MAX_DELAY, minimum=0.0)
        )
        self.retry_jitter = retry_jitter
        self._sleep_fn = sleep_fn

        self._validate_settings()

        if client is not None:
            self._client = client
            return

        resolved_api_key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
        if not resolved_api_key:
            raise GeminiConfigurationError(
                "GEMINI_API_KEY is required. Set the GEMINI_API_KEY environment variable."
            )

        timeout_ms = max(1, int(round(self.timeout_seconds * 1000)))
        self._client = genai.Client(
            api_key=resolved_api_key,
            http_options=genai_types.HttpOptions(
                timeout=timeout_ms,
                # GeminiService owns the bounded retry policy. Leaving this
                # unset makes google-genai default to five HTTP attempts per
                # service attempt, multiplying request duration and retries.
                retry_options=genai_types.HttpRetryOptions(attempts=1),
            ),
        )

    @staticmethod
    def _resolve_model(model: Optional[str]) -> str:
        raw = model if model is not None else os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        cleaned = raw.strip()
        if not cleaned:
            raise GeminiConfigurationError("GEMINI_MODEL must not be empty.")
        return cleaned

    def _validate_settings(self) -> None:
        if self.timeout_seconds <= 0:
            raise GeminiConfigurationError("timeout_seconds must be > 0.")
        if self.max_retries < 0:
            raise GeminiConfigurationError("max_retries must be >= 0.")
        if self.retry_base_delay < 0:
            raise GeminiConfigurationError("retry_base_delay must be >= 0.")
        if self.retry_max_delay < self.retry_base_delay:
            raise GeminiConfigurationError("retry_max_delay must be >= retry_base_delay.")
        if self.retry_jitter < 0:
            raise GeminiConfigurationError("retry_jitter must be >= 0.")

    def _compute_backoff_delay(self, retry_attempt: int) -> float:
        base = min(self.retry_max_delay, self.retry_base_delay * (2**retry_attempt))
        if self.retry_jitter <= 0 or base <= 0:
            return base
        jitter = random.uniform(0.0, base * self.retry_jitter)
        return min(self.retry_max_delay, base + jitter)

    def _sleep(self, delay: float) -> None:
        if delay <= 0:
            return
        sleep = self._sleep_fn if self._sleep_fn is not None else time.sleep
        sleep(delay)

    @staticmethod
    def validate_json_response(raw_text: Optional[str], response_schema: type[TModel]) -> TModel:
        """Parse raw JSON text and validate it against the given Pydantic schema."""
        if raw_text is None or not raw_text.strip():
            raise GeminiMalformedResponseError("Gemini returned an empty response instead of JSON.")

        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise GeminiMalformedResponseError(f"Gemini returned malformed JSON: {exc}") from exc

        try:
            return response_schema.model_validate(payload)
        except ValidationError as exc:
            raise GeminiValidationError(
                f"Gemini JSON response failed {response_schema.__name__} validation: {exc}"
            ) from exc

    @staticmethod
    def _wrap_api_exception(exc: Exception) -> GeminiAPIError:
        status_code = _http_status_code(exc)
        if _is_rate_limit_error(exc):
            return GeminiRateLimitError(
                "Gemini API rate limit exceeded.",
                status_code=status_code or 429,
            )
        if _is_timeout_error(exc):
            return GeminiTimeoutError(
                "Gemini API request timed out.",
                status_code=status_code,
            )
        return GeminiAPIError("Gemini API request failed.", status_code=status_code)

    def generate_json(
        self,
        content: str,
        response_schema: type[TModel],
        *,
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = 0.2,
        max_output_tokens: Optional[int] = None,
    ) -> TModel:
        """Generate a structured JSON response and validate it with a Pydantic model.

        Args:
            content: Input data/text to be processed by Gemini (kept separate from system_prompt).
            response_schema: Pydantic BaseModel subclass defining the expected output structure.
            system_prompt: Optional system instructions defining the agent role and rules.
            model: Optional per-call model override; defaults to configured GEMINI_MODEL.
            temperature: Sampling temperature passed in generation config.
            max_output_tokens: Optional upper bound on generated tokens.

        Returns:
            An instance of `response_schema` populated and validated from Gemini's JSON output.
        """
        if not isinstance(content, str) or not content.strip():
            raise ValueError("content must be a non-empty string.")
        if not (isinstance(response_schema, type) and issubclass(response_schema, BaseModel)):
            raise TypeError("response_schema must be a Pydantic BaseModel subclass.")

        target_model = self._resolve_model(model) if model is not None else self.model
        generation_config: dict[str, Any] = {}
        if temperature is not None:
            generation_config["temperature"] = temperature
        if max_output_tokens is not None:
            generation_config["max_output_tokens"] = max_output_tokens
        request: dict[str, Any] = {
            "model": target_model,
            "input": content,
            "response_format": response_schema.model_json_schema(),
            "timeout": self.timeout_seconds,
        }
        if generation_config:
            request["generation_config"] = generation_config
        if system_prompt is not None and system_prompt.strip():
            request["system_instruction"] = system_prompt.strip()

        last_exc: Optional[Exception] = None
        total_attempts = 1 + self.max_retries

        for attempt in range(total_attempts):
            try:
                response = self._client.interactions.create(**request)
                if not hasattr(response, "output_text"):
                    raise GeminiMalformedResponseError(
                        "Gemini Interactions API response did not contain output_text."
                    )
                output_text = response.output_text
                if output_text is not None and not isinstance(output_text, str):
                    raise GeminiMalformedResponseError(
                        "Gemini Interactions API returned output_text in an unexpected format."
                    )
                return self.validate_json_response(output_text, response_schema)
            except (GeminiMalformedResponseError, GeminiValidationError):
                raise
            except Exception as exc:
                if _is_retryable_error(exc):
                    last_exc = exc
                    if attempt >= self.max_retries:
                        raise self._wrap_api_exception(exc) from exc
                    delay = self._compute_backoff_delay(attempt)
                    logger.warning(
                        "Transient Gemini error on attempt %d/%d (%s); retrying in %.2fs.",
                        attempt + 1,
                        total_attempts,
                        type(exc).__name__,
                        delay,
                    )
                    self._sleep(delay)
                    continue
                if isinstance(exc, genai_errors.APIError) or _http_status_code(exc) is not None:
                    raise self._wrap_api_exception(exc) from exc
                raise GeminiAPIError(
                    f"Unexpected Gemini client error ({type(exc).__name__})."
                ) from exc

        assert last_exc is not None
        raise self._wrap_api_exception(last_exc) from last_exc
