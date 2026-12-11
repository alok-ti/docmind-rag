"""Gemini retrieval embeddings with consistent task types and dimensionality."""
import math

from google import genai
from google.genai import types

from backend.config import get_settings


def embed_texts(texts: list[str], *, task_type: str) -> list[list[float]]:
    if not texts:
        return []
    settings = get_settings()
    if not settings.gemini_api_key:
        raise RuntimeError('GEMINI_API_KEY is required to generate embeddings')
    vectors: list[list[float]] = []
    with genai.Client(api_key=settings.gemini_api_key) as client:
        # Bound request size; validate each batch before persisting any document.
        for start in range(0, len(texts), 32):
            batch = texts[start:start + 32]
            result = client.models.embed_content(
                model=settings.gemini_embedding_model, contents=batch,
                config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=settings.embedding_dimensions),
            )
            embeddings = result.embeddings or []
            if len(embeddings) != len(batch):
                raise RuntimeError('Gemini returned an unexpected number of embeddings')
            for embedding in embeddings:
                values = embedding.values
                if values is None or len(values) != settings.embedding_dimensions or any(not math.isfinite(v) for v in values):
                    raise RuntimeError('Gemini returned an invalid embedding dimension or value')
                norm = math.sqrt(sum(v * v for v in values))
                if not math.isfinite(norm) or norm == 0:
                    raise RuntimeError('Gemini returned a zero or invalid embedding')
                vectors.append([v / norm for v in values])
    return vectors


def embed_documents(texts: list[str]) -> list[list[float]]:
    return embed_texts(texts, task_type='RETRIEVAL_DOCUMENT')


def embed_query(text: str) -> list[float]:
    return embed_texts([text], task_type='RETRIEVAL_QUERY')[0]
