"""Authentication and atomic per-identity sliding-window rate limiting."""
import hashlib
import hmac
import math
import ipaddress
import logging
import uuid

import jwt
from fastapi import Request, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from redis.exceptions import RedisError

from backend.config import get_settings
from backend.services.cache import client

# Server time prevents clock skew across application instances. Each request gets a unique member.
SLIDING_WINDOW = '''
local t = redis.call('TIME')
local now = t[1] * 1000 + math.floor(t[2] / 1000)
local window = tonumber(ARGV[1])
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now - window)
local count = redis.call('ZCARD', KEYS[1])
if count >= tonumber(ARGV[2]) then
  local first = redis.call('ZRANGE', KEYS[1], 0, 0, 'WITHSCORES')
  return {0, math.max(1, window - (now - tonumber(first[2])))}
end
redis.call('ZADD', KEYS[1], now, ARGV[3])
redis.call('PEXPIRE', KEYS[1], window)
return {1, 0}
'''


def identity(request: Request) -> str | None:
    s = get_settings()
    api_key = request.headers.get('x-api-key')
    bearer = request.headers.get('authorization', '')
    if api_key:
        if s.docmind_api_key and hmac.compare_digest(api_key, s.docmind_api_key):
            return 'api:' + hashlib.sha256(api_key.encode()).hexdigest()
        return None
    if bearer:
        if not bearer.startswith('Bearer ') or not (s.jwt_secret and s.jwt_issuer and s.jwt_audience):
            return None
        try:
            claims = jwt.decode(bearer[7:], s.jwt_secret, algorithms=['HS256'], audience=s.jwt_audience,
                                issuer=s.jwt_issuer, options={'require': ['exp', 'iat', 'iss', 'aud', 'sub']})
            return 'jwt:' + hashlib.sha256(claims['sub'].encode()).hexdigest()
        except (jwt.PyJWTError, TypeError, AttributeError):
            return None
    if s.public_demo_mode:
        # Behind the configured proxy use the same client identity as endpoint limits.
        return 'ip:' + client_ip(request)
    return None


def check_limit(subject: str) -> tuple[bool, int]:
    settings = get_settings()
    bucket = hashlib.sha256(subject.encode()).hexdigest()
    with client() as redis:
        allowed, wait = redis.eval(SLIDING_WINDOW, 1, 'docmind:rate:' + bucket,
                                   settings.rate_limit_window_seconds * 1000,
                                   settings.rate_limit_requests, uuid.uuid4().hex)
    return bool(allowed), math.ceil(wait / 1000)


async def gateway(request: Request, call_next):
    if not request.url.path.startswith('/api/v1/'):
        return await call_next(request)
    subject = identity(request)
    if subject is None:
        return JSONResponse(status_code=401, content={'detail': 'Unauthorized'},
                            headers={'WWW-Authenticate': 'Bearer'})
    try:
        allowed, wait = await run_in_threadpool(check_limit, subject)
    except Exception:
        logging.getLogger(__name__).warning('Rate limiter unavailable; allowing request', exc_info=True)
        return await call_next(request)
    if not allowed:
        return JSONResponse(status_code=429, content={'detail': 'Rate limit exceeded'},
                            headers={'Retry-After': str(wait)})
    return await call_next(request)


def client_ip(request: Request) -> str:
    # Deploy only behind a proxy that overwrites X-Forwarded-For.
    value = request.headers.get('x-forwarded-for', '').split(',')[0].strip()
    try:
        return str(ipaddress.ip_address(value))
    except ValueError:
        return request.client.host if request.client else 'unknown'


def hourly_limit(kind: str):
    async def dependency(request: Request):
        settings = get_settings()
        limit = settings.rate_limit_chat_per_hour if kind == 'chat' else settings.rate_limit_ingest_per_hour
        bucket = hashlib.sha256(client_ip(request).encode()).hexdigest()
        def check():
            with client() as redis:
                allowed, wait = redis.eval(SLIDING_WINDOW, 1, f'docmind:rate:{kind}:{bucket}', 3600000, limit, uuid.uuid4().hex)
                return bool(allowed), math.ceil(wait / 1000)
        try:
            allowed, wait = await run_in_threadpool(check)
        except Exception:
            logging.getLogger(__name__).warning('Hourly rate limiter unavailable; allowing request', exc_info=True)
            return
        if not allowed:
            raise HTTPException(status_code=429, detail='Rate limit reached; please retry later.', headers={'Retry-After': str(wait)})
    return dependency
