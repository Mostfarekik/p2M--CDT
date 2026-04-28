from __future__ import annotations

from typing import Any, Mapping

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from config import Settings, get_settings
from firebase_service import (
    FirebaseInitializationError,
    FirebaseVerificationError,
    verify_firebase_token,
)

router = APIRouter(prefix="/auth", tags=["auth"])

_bearer = HTTPBearer(auto_error=False)


def get_current_user(
    creds: HTTPAuthorizationCredentials | None = Depends(_bearer),
    settings: Settings = Depends(get_settings),
) -> Mapping[str, Any]:
    if not settings.AUTH_ENABLED:
        return {"uid": None, "auth_disabled": True}

    if creds is None or creds.scheme.lower() != "bearer" or not creds.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing bearer token",
        )

    try:
        claims = verify_firebase_token(creds.credentials, settings)
    except FirebaseInitializationError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication service not configured",
        )
    except FirebaseVerificationError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
        )

    uid = claims.get("uid") or claims.get("sub")
    return {"uid": uid, "claims": dict(claims)}


def require_current_user(
    creds: HTTPAuthorizationCredentials | None = Depends(_bearer),
    settings: Settings = Depends(get_settings),
) -> Mapping[str, Any]:
    """Strict auth dependency.

    Enforces Bearer auth when AUTH is enabled.
    If AUTH is disabled (AUTH_ENABLED=False), this returns an auth-disabled user
    object to allow local development/testing.
    """

    if not settings.AUTH_ENABLED:
        return {"uid": None, "auth_disabled": True}

    if creds is None or creds.scheme.lower() != "bearer" or not creds.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing bearer token",
        )

    try:
        claims = verify_firebase_token(creds.credentials, settings)
    except FirebaseInitializationError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication service not configured",
        )
    except FirebaseVerificationError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
        )

    uid = claims.get("uid") or claims.get("sub")
    return {"uid": uid, "claims": dict(claims)}


@router.get("/me")
def me(user: Mapping[str, Any] = Depends(get_current_user)) -> Mapping[str, Any]:
    return user
