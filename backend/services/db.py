import psycopg
from redis import Redis

from backend.config import get_settings


def connect():
    return psycopg.connect(get_settings().database_url, connect_timeout=5)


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
