from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', extra='ignore')
    database_url: str = 'postgresql://docmind:docmind@localhost:5432/docmind'
    redis_url: str = 'redis://localhost:6379/0'
    gemini_api_key: str = ''
    gemini_embedding_model: str = 'gemini-embedding-001'
    gemini_chat_model: str = 'gemini-3.5-flash-lite'
    embedding_dimensions: int = Field(default=768, ge=1, le=2000)
    chunk_max_tokens: int = Field(default=500, ge=16, le=8000)
    enable_contextual_retrieval: bool = True
    contextual_max_concurrency: int = Field(default=3, ge=1, le=3)
    reranker_provider: Literal['local', 'api'] = 'api'
    cohere_api_key: str = ''
    cohere_rerank_model: str = 'rerank-v3.5'
    rerank_relevance_threshold: float = 0.1
    min_rerank_score: float = 0.20
    min_rrf_score: float = Field(default=0.02, ge=0)
    cors_origins: str = '*'
    db_pool_min_size: int = Field(default=1, ge=1)
    db_pool_max_size: int = Field(default=10, ge=1)
    rrf_vector_weight: float = Field(default=1.0, ge=0)
    rrf_keyword_weight: float = Field(default=1.0, ge=0)
    rrf_k: int = Field(default=60, ge=1)
    cache_ttl_seconds: int = Field(default=300, ge=1)
    rate_limit_requests: int = Field(default=60, ge=1)
    rate_limit_window_seconds: int = Field(default=60, ge=1)
    rate_limit_chat_per_hour: int = Field(default=30, ge=1)
    rate_limit_ingest_per_hour: int = Field(default=10, ge=1)
    max_upload_size_mb: int = Field(default=5, ge=1, le=100)
    admin_api_key: str = ''
    public_demo_mode: bool = True
    docmind_api_key: str = ''
    jwt_secret: str = ''
    jwt_issuer: str = ''
    jwt_audience: str = ''


@lru_cache
def get_settings() -> Settings:
    return Settings()
