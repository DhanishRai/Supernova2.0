"""Gemini embedding generation with dimension validation, retries, and mock support."""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import time
from typing import Callable, Optional, Protocol, Sequence

from knowledge.okf.schema import DocumentChunk, UnifiedKnowledgeBundle, _BaseKnowledgeEntity

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class EmbeddingError(RuntimeError):
    """Raised when embedding generation fails or returns invalid dimensions."""


class Embedder(Protocol):
    """Protocol for text embedding providers."""

    @property
    def dimension(self) -> int: ...

    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def validate_vectors(vectors: Sequence[Sequence[float]], expected_dim: int) -> None:
    """Validate that every embedding vector matches the expected dimensionality."""
    for idx, vec in enumerate(vectors):
        if len(vec) != expected_dim:
            raise EmbeddingError(
                f"Vector at index {idx} has dimension {len(vec)}, expected {expected_dim}."
            )


def _is_retryable_error(exc: Exception) -> bool:
    """Detect transient or rate-limit API errors suitable for retry."""
    msg = str(exc).lower()
    retry_markers = ("429", "rate limit", "resource_exhausted", "quota", "503", "500", "timeout", "temporarily")
    return any(marker in msg for marker in retry_markers)


class GeminiEmbedder:
    """Embedding generator backed by Google Gemini API with retry and dimension checks."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        dimension: Optional[int] = None,
        max_retries: int = 3,
        backoff_seconds: float = 1.0,
        client: Optional[object] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        resolved_key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
        if client is None and not resolved_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiEmbedder.")

        if client is None:
            from google import genai

            client = genai.Client(api_key=resolved_key)

        self._client = client
        self._model = model or os.getenv("GEMINI_EMBEDDING_MODEL", "text-embedding-004")
        self._dimension = dimension or int(os.getenv("EMBEDDING_DIM", "768"))
        self._max_retries = max(1, max_retries)
        self._backoff_seconds = max(0.0, backoff_seconds)
        self._sleep = sleep_fn

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model_name(self) -> str:
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate and validate embeddings for a batch of texts."""
        if not texts:
            return []

        last_exc: Optional[Exception] = None
        for attempt in range(1, self._max_retries + 1):
            try:
                try:
                    embed_kwargs: dict[str, object] = {
                        "model": self._model,
                        "contents": texts,
                    }
                    if self._dimension:
                        embed_kwargs["config"] = {"output_dimensionality": self._dimension}
                    response = self._client.models.embed_content(**embed_kwargs)  # type: ignore[attr-defined]
                except TypeError:
                    response = self._client.models.embed_content(  # type: ignore[attr-defined]
                        model=self._model,
                        contents=texts,
                    )
                vectors = [list(emb.values) for emb in response.embeddings]
                if len(vectors) != len(texts):
                    raise EmbeddingError(
                        f"Expected {len(texts)} embeddings, received {len(vectors)}."
                    )
                validate_vectors(vectors, self._dimension)
                return vectors
            except EmbeddingError:
                raise
            except Exception as exc:
                last_exc = exc
                if attempt < self._max_retries and _is_retryable_error(exc):
                    delay = self._backoff_seconds * (2 ** (attempt - 1))
                    logger.warning(
                        "Gemini embedding attempt %d/%d failed (%s). Retrying in %.2fs.",
                        attempt,
                        self._max_retries,
                        exc,
                        delay,
                    )
                    self._sleep(delay)
                    continue
                break

        raise EmbeddingError(f"Gemini embedding generation failed: {last_exc}") from last_exc

    def embed_query(self, text: str) -> list[float]:
        """Generate and validate an embedding vector for a query string."""
        return self.embed_texts([text])[0]


class MockEmbedder:
    """Deterministic feature-hashed embedder for offline tests without API calls."""

    def __init__(self, dimension: int = 768) -> None:
        if dimension <= 0:
            raise ValueError("Embedding dimension must be positive.")
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors = [self._embed_one(t) for t in texts]
        validate_vectors(vectors, self._dimension)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dimension
        tokens = _TOKEN_RE.findall(text.lower()) or ["_empty_"]
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self._dimension
            sign = 1.0 if (digest[4] % 2 == 0) else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec


def format_entity_for_embedding(entity: _BaseKnowledgeEntity) -> str:
    """Format a structured OKF entity into descriptive text for semantic embedding."""
    parts = [f"[{entity.entity_type}] {entity.name}"]
    if entity.description and entity.description != entity.name:
        parts.append(entity.description)
    return ". ".join(parts)


def embed_document_chunks(
    embedder: Embedder,
    chunks: list[DocumentChunk],
) -> list[list[float]]:
    """Generate and validate embeddings for a list of Step 1 DocumentChunks."""
    if not chunks:
        return []
    texts = [chunk.text for chunk in chunks]
    vectors = embedder.embed_texts(texts)
    validate_vectors(vectors, embedder.dimension)
    return vectors


def embed_knowledge_bundle(
    embedder: Embedder,
    bundle: UnifiedKnowledgeBundle,
) -> tuple[list[DocumentChunk], list[list[float]], list[_BaseKnowledgeEntity], list[list[float]]]:
    """Generate validated embeddings for all chunks and structured entities in a bundle."""
    all_chunks = [chunk for doc in bundle.documents for chunk in doc.chunks]
    chunk_vectors = embed_document_chunks(embedder, all_chunks)

    entities = bundle.all_entities()
    entity_texts = [format_entity_for_embedding(entity) for entity in entities]
    entity_vectors = embedder.embed_texts(entity_texts) if entity_texts else []
    validate_vectors(entity_vectors, embedder.dimension)

    return all_chunks, chunk_vectors, entities, entity_vectors


def get_embedder(prefer_mock: bool = False) -> Embedder:
    """Return GeminiEmbedder when GEMINI_API_KEY is set, otherwise MockEmbedder."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    dim = int(os.getenv("EMBEDDING_DIM", "768"))
    if prefer_mock or not api_key or api_key == "your_gemini_api_key_here":
        logger.info("Using deterministic MockEmbedder (dim=%d).", dim)
        return MockEmbedder(dimension=dim)
    return GeminiEmbedder(api_key=api_key, dimension=dim)

