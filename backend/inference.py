from __future__ import annotations

import base64
import io
from typing import Any, Mapping

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from PIL import Image
import torch

from auth import get_current_user
from model_loader import get_model
from preprocessing import preprocess
from utils import get_logger

logger = get_logger(__name__)

router = APIRouter(tags=["inference"])

_CLASS_NAMES: dict[int, str] = {i: str(i) for i in range(6)}


class InferenceRequest(BaseModel):
    model: str = Field(..., description="Model name: mobilenetv3 | densenet121")
    image_base64: str = Field(..., description="Base64-encoded image bytes")


def run_inference(model: torch.nn.Module, input_tensor: torch.Tensor) -> dict[str, Any]:
    """Run a forward pass and return score/class/confidence.

    Input:
      - model: torch.nn.Module
      - input_tensor: torch.Tensor shaped [1,3,224,224]

    Ensures:
      - No gradient tracking (torch.inference_mode)
      - CPU-only
      - Deterministic behavior as far as CPU + eval() allows
    """

    if not isinstance(input_tensor, torch.Tensor):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid input tensor",
        )

    if tuple(input_tensor.shape) != (1, 3, 224, 224):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid input tensor shape; expected [1,3,224,224]",
        )

    # Enforce CPU-only.
    device = torch.device("cpu")
    model = model.to(device)
    model.eval()
    x = input_tensor.to(device)

    with torch.inference_mode():
        outputs = model(x)

        # Some models may return tuples/lists (e.g. auxiliary outputs).
        if isinstance(outputs, (tuple, list)):
            outputs = outputs[0]

        if not isinstance(outputs, torch.Tensor):
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Model output is not a tensor",
            )

        logits = outputs
        if logits.ndim == 1:
            logits = logits.unsqueeze(0)

        if logits.ndim != 2:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Unexpected model output shape",
            )

        probs = torch.softmax(logits, dim=1)
        pred_idx = int(torch.argmax(probs, dim=1).item())
        confidence = float(torch.max(probs, dim=1).values.item())

        if pred_idx not in _CLASS_NAMES:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Predicted class index out of expected range 0-5",
            )

        score = pred_idx
        class_name = _CLASS_NAMES[pred_idx]

        return {
            "score": int(score),
            "class_name": class_name,
            "confidence": float(confidence),
        }


@router.post("/infer")
def infer(
    payload: InferenceRequest,
    user: Mapping[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    _ = user  # ensures dependency is evaluated without leaking claims into logs

    try:
        image_bytes = base64.b64decode(payload.image_base64, validate=True)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid base64 image",
        ) from exc

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            pil_img = img.copy()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid image",
        ) from exc

    model = get_model(payload.model)
    input_tensor = preprocess(pil_img)
    return run_inference(model, input_tensor)
