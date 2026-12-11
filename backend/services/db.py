"""Pooled PostgreSQL connections for the API, with standalone CLI compatibility."""
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import psycopg
from psycopg_pool import ConnectionPool
from redis import Redis

from backend.config import get_settings

_pool: ConnectionPool | None = None


def open_pool() -> None:
    global _pool
    settings = get_settings()
    if settings.db_pool_min_size > settings.db_pool_max_size:
        raise ValueError('DB_POOL_MIN_SIZE must be <= DB_POOL_MAX_SIZE')
    pool = ConnectionPool(conninfo=settings.database_url, min_size=settings.db_pool_min_size,
                          max_size=settings.db_pool_max_size, kwargs={'connect_timeout': 5, 'prepare_threshold': None},
                          check=ConnectionPool.check_connection, open=False, timeout=15,
                          max_idle=300, max_lifetime=1800, reconnect_timeout=300)
    try:
        pool.open(wait=True, timeout=30)
        with pool.connection() as conn, conn.cursor() as cur:
            # Serialize idempotent DDL between simultaneously starting workers.
            cur.execute('SELECT pg_advisory_xact_lock(%s)', (244810998103,))
            cur.execute((Path(__file__).resolve().parents[1] / 'schema.sql').read_text())
            cur.execute('DELETE FROM documents WHERE expires_at IS NOT NULL AND expires_at < NOW()')
        _pool = pool
    except BaseException:
        pool.close()
        raise


def close_pool() -> None:
    global _pool
    pool, _pool = _pool, None
    if pool is not None:
        pool.close()


@contextmanager
def connect() -> Iterator[psycopg.Connection]:
    if _pool is not None:
        # Pool connection context commits/rolls back before returning the connection.
        with _pool.connection() as conn:
            yield conn
    else:
        # Seed/eval scripts do not run FastAPI lifespan; preserve their CLI behavior.
        with psycopg.connect(get_settings().database_url, connect_timeout=5) as conn:
            yield conn


def health_check() -> dict:
    result = {}
    try:
        with connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT 1, extversion FROM pg_extension WHERE extname = 'vector'")
            row = cur.fetchone()
            result['postgres'] = 'ok'
            result['pgvector'] = row[1] if row else 'missing'
    except Exception:
        result.update(postgres='unavailable', pgvector='unavailable')
    try:
        with Redis.from_url(get_settings().redis_url, socket_connect_timeout=3, socket_timeout=3) as redis:
            result['redis'] = 'ok' if redis.ping() else 'unavailable'
    except Exception:
        result['redis'] = 'unavailable'
    return result
