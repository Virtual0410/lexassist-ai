"""
Simple header-based API key auth. This is deliberately NOT OAuth/JWT -
you asked for "simple API key auth middleware" and that's what a lot of
internal legal-tooling actually uses at the MVP stage. Calling this out
explicitly: this is fine for an internal tool or demo, NOT sufficient for
a multi-tenant public product (no per-key rate limiting, no key rotation,
no scopes). Say that in an interview if asked - it shows you know the
difference between "shipped" and "production-grade."
"""
from fastapi import Header, HTTPException, status

from app.config import settings


def verify_api_key(x_api_key: str = Header(..., alias="X-API-Key")) -> str:
    if x_api_key != settings.api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
        )
    return x_api_key
