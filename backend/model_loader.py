from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any

import torch
import torch.nn as nn
import torchvision.models as tv_models
from fastapi import HTTPException, status


_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

_MODEL_FILES: dict[str, Path] = {
    "mobilenetv3": _MODELS_DIR / "mobilenetv3.pth",
    "densenet121": _MODELS_DIR / "densenet121.pth",
}

_model_cache: dict[str, torch.nn.Module] = {}
_model_cache_lock = Lock()


def _strip_orig_mod_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    # Torch compile can prefix keys with "_orig_mod.".
    if not any(k.startswith("_orig_mod.") for k in state_dict.keys()):
        return state_dict
    return {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}


def _strip_module_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    # DataParallel/DistributedDataParallel can prefix keys with "module.".
    if not any(k.startswith("module.") for k in state_dict.keys()):
        return state_dict
    return {k.removeprefix("module."): v for k, v in state_dict.items()}


def _extract_state_dict(obj: Any) -> dict[str, Any]:
    if isinstance(obj, dict):
        for key in ("state_dict", "model_state_dict"):
            if key in obj and isinstance(obj[key], dict):
                return obj[key]
        # Common case: the dict itself is the state_dict
        if all(isinstance(k, str) for k in obj.keys()):
            return obj  # type: ignore[return-value]
    raise TypeError("Unsupported checkpoint format; expected a state_dict dictionary")


def _resolve_weights_path(path: Path) -> Path:
    """Resolve model path, tolerating case-only mismatches.

    This keeps development on Windows working while remaining explicit about the
    expected file name for Linux deployments.
    """

    if path.exists() and path.is_file():
        return path

    parent = path.parent
    if parent.exists() and parent.is_dir():
        wanted = path.name.lower()
        for candidate in parent.iterdir():
            if candidate.is_file() and candidate.name.lower() == wanted:
                return candidate

    return path


def _load_checkpoint(path: Path) -> dict[str, Any]:
    path = _resolve_weights_path(path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Model weights not found: {path}")

    # Prefer weights-only loading (mitigates pickle risks).
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError as exc:
        raise RuntimeError(
            "This backend requires a torch version that supports weights_only=True. "
            "Upgrade torch per requirements.txt."
        ) from exc

    state_dict = _extract_state_dict(obj)
    state_dict = _strip_orig_mod_prefix(state_dict)
    state_dict = _strip_module_prefix(state_dict)
    return state_dict


def _build_model(model_name: str, state_dict: dict[str, Any] | None = None) -> torch.nn.Module:
    if model_name == "mobilenetv3":
        model = tv_models.mobilenet_v3_large(weights=None, num_classes=6)
    elif model_name == "densenet121":
        model = tv_models.densenet121(weights=None, num_classes=6)

        # Some training code wraps the classifier as nn.Sequential(dropout, linear),
        # which produces checkpoint keys like "classifier.1.weight".
        if state_dict is not None and any(k.startswith("classifier.1.") for k in state_dict.keys()):
            if isinstance(model.classifier, nn.Linear):
                model.classifier = nn.Sequential(nn.Dropout(p=0.0), model.classifier)
    else:
        # get_model() validates, but keep this safe.
        raise ValueError(f"Unsupported model: {model_name}")

    model.to(torch.device("cpu"))
    model.eval()
    return model


def get_model(model_name: str) -> torch.nn.Module:
    """Return a cached CPU-only PyTorch model instance.

    Raises HTTPException(400) when the model name is invalid.
    """

    if model_name not in _MODEL_FILES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid model_name. Supported: {sorted(_MODEL_FILES.keys())}",
        )

    with _model_cache_lock:
        cached = _model_cache.get(model_name)
        if cached is not None:
            return cached

        state_dict = _load_checkpoint(_MODEL_FILES[model_name])
        model = _build_model(model_name, state_dict=state_dict)
        model.load_state_dict(state_dict, strict=True)

        _model_cache[model_name] = model
        return model


@dataclass(frozen=True)
class ModelResources:
    """Backward-compatible container used elsewhere in the scaffold."""

    model: Any | None
    version: str | None = None


class ModelLoader:
    """Backward-compatible loader used by the current /infer stub.

    This intentionally does not load any model weights yet.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._resources: ModelResources | None = None

    def load(self) -> ModelResources:
        with self._lock:
            if self._resources is None:
                self._resources = ModelResources(model=None, version=None)
            return self._resources

    def get(self) -> ModelResources:
        return self.load()

    @property
    def is_loaded(self) -> bool:
        return self._resources is not None
