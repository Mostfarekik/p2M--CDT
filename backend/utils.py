from __future__ import annotations

import logging
import sys
from typing import Any

from fastapi import APIRouter


def configure_logging(level: str) -> None:
    numeric_level = logging.getLevelName(level.upper())
    if not isinstance(numeric_level, int):
        numeric_level = logging.INFO

    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    # Keep Uvicorn loggers in sync with app log level.
    for logger_name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logging.getLogger(logger_name).setLevel(numeric_level)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


health_router = APIRouter(tags=["health"])


@health_router.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok"}
