"""
Redis cache keyed on a normalized hash of the query text.

Honest limitation: this caches EXACT (normalized) query matches, not
semantically similar ones. "What's the termination clause?" and "How do I
end this agreement?" won't hit the same cache entry even though they mean
roughly the same thing. True semantic caching (embed the query, check
cosine similarity against cached query embeddings) is the natural next
step - noted in the README as a stretch improvement rather than faked here.
"""
from __future__ import annotations

import hashlib
import json

import redis

from app.config import settings

_client: redis.Redis | None = None


def get_redis() -> redis.Redis:
    global _client
    if _client is None:
        _client = redis.from_url(settings.redis_url, decode_responses=True)
    return _client


def _cache_key(query: str) -> str:
    normalized = " ".join(query.strip().lower().split())
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return f"lexassist:query:{digest}"


def get_cached_response(query: str) -> dict | None:
    try:
        client = get_redis()
        raw = client.get(_cache_key(query))
        return json.loads(raw) if raw else None
    except redis.exceptions.RedisError:
        # Cache is an optimization, not a dependency - if Redis is down,
        # degrade to "always miss" rather than crashing the request.
        return None


def set_cached_response(query: str, payload: dict) -> None:
    try:
        client = get_redis()
        client.setex(_cache_key(query), settings.cache_ttl_seconds, json.dumps(payload))
    except redis.exceptions.RedisError:
        pass
