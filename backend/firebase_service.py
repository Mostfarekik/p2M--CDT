from __future__ import annotations

import json
import logging
from typing import Any, Mapping

import firebase_admin
from firebase_admin import auth as firebase_auth
from firebase_admin import credentials

from config import Settings

logger = logging.getLogger(__name__)

_app: firebase_admin.App | None = None


class FirebaseInitializationError(RuntimeError):
    pass


class FirebaseVerificationError(RuntimeError):
    pass


def init_firebase(settings: Settings) -> firebase_admin.App:
    """Initialize Firebase Admin SDK (idempotent)."""

    global _app
    if _app is not None:
        return _app

    try:
        _app = firebase_admin.get_app()
        return _app
    except ValueError:
        pass

    try:
        cred = credentials.ApplicationDefault()

        if settings.FIREBASE_CREDENTIALS_FILE:
            cred = credentials.Certificate(settings.FIREBASE_CREDENTIALS_FILE)
        elif settings.FIREBASE_CREDENTIALS_JSON:
            info = json.loads(settings.FIREBASE_CREDENTIALS_JSON)
            cred = credentials.Certificate(info)

        options: dict[str, Any] = {}
        if settings.FIREBASE_PROJECT_ID:
            options["projectId"] = settings.FIREBASE_PROJECT_ID

        _app = firebase_admin.initialize_app(cred, options) if options else firebase_admin.initialize_app(cred)
        logger.info("Firebase initialized")
        return _app
    except Exception as exc:
        logger.exception("Failed to initialize Firebase Admin SDK")
        raise FirebaseInitializationError("Firebase Admin SDK is not configured correctly") from exc


def verify_firebase_token(token: str, settings: Settings) -> Mapping[str, Any]:
    try:
        init_firebase(settings)
        return firebase_auth.verify_id_token(token, check_revoked=settings.FIREBASE_CHECK_REVOKED)
    except FirebaseInitializationError:
        raise
    except Exception as exc:
        raise FirebaseVerificationError("Token verification failed") from exc
