from __future__ import annotations

import base64
import io
from typing import Any, Mapping
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from pydantic import BaseModel, Field
from PIL import Image

from auth import get_current_user
from explain_gradcam import save_gradcam_report_png_with_metrics, save_gradcam_triptych_png_with_metrics
from inference import run_inference
from model_loader import get_model
from preprocessing import preprocess
from utils import get_logger

logger = get_logger(__name__)

router = APIRouter(tags=["gradcam"])


class GradcamRequest(BaseModel):
    model: str = Field(..., description="Model name: mobilenetv3 | densenet121")
    image_base64: str = Field(..., description="Base64-encoded image bytes")
    true_label: int | None = Field(None, description="Optional ground-truth label for display")
    format: str = Field("report", description="Output image: report | triptych")
    image_id: int | None = Field(None, description="Optional image index for report title")


@router.post("/gradcam")
def gradcam(
    payload: GradcamRequest,
    user: Mapping[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    _ = user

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

    prediction = run_inference(model, input_tensor)

    fmt = (payload.format or "report").lower().strip()
    if fmt == "triptych":
        out_path, pred_idx, metrics = save_gradcam_triptych_png_with_metrics(
            model=model,
            input_tensor=input_tensor,
            original_image=pil_img,
            true_label=payload.true_label,
        )
    else:
        out_path, pred_idx, probs, cam_metrics = save_gradcam_report_png_with_metrics(
            model=model,
            input_tensor=input_tensor,
            original_image=pil_img,
            class_names=[str(i) for i in range(6)],
            true_label=payload.true_label,
            figure_title=(
                f"Image {payload.image_id} | True: {payload.true_label} | "
                f"Pred: {prediction['score']} ({prediction['confidence'] * 100.0:.1f}%)"
                if payload.image_id is not None and payload.true_label is not None
                else None
            ),
        )
        metrics = {"cam_metrics": cam_metrics}

    if out_path is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Grad-CAM could not be generated for this model",
        )

    logger.info("Grad-CAM triptych saved: %s", out_path)

    filename = Path(out_path).name
    return {
        "path": out_path,
        "url": f"/outputs/{filename}",
        "format": fmt,
        "prediction": prediction,
        "probabilities": probs if fmt != "triptych" else None,
        "gradcam": {
            "pred_idx": pred_idx,
            "quantitative": (metrics or {}).get("quantitative"),
            "cam_metrics": (metrics or {}).get("cam_metrics"),
        },
    }


@router.post("/gradcam/upload")
async def gradcam_upload(
    model: str = Form(..., description="Model name: mobilenetv3 | densenet121"),
    file: UploadFile = File(..., description="Image file from camera/gallery"),
    format: str = Form("report", description="Output image: report | triptych"),
    true_label: int | None = Form(None, description="Optional ground-truth label for display"),
    image_id: int | None = Form(None, description="Optional image index for report title"),
    user: Mapping[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    _ = user

    try:
        image_bytes = await file.read()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not read uploaded file",
        ) from exc

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            pil_img = img.copy()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid image",
        ) from exc

    loaded_model = get_model(model)
    input_tensor = preprocess(pil_img)

    prediction = run_inference(loaded_model, input_tensor)

    fmt = (format or "report").lower().strip()
    if fmt == "triptych":
        out_path, pred_idx, metrics = save_gradcam_triptych_png_with_metrics(
            model=loaded_model,
            input_tensor=input_tensor,
            original_image=pil_img,
            true_label=true_label,
        )
    else:
        out_path, pred_idx, probs, cam_metrics = save_gradcam_report_png_with_metrics(
            model=loaded_model,
            input_tensor=input_tensor,
            original_image=pil_img,
            class_names=[str(i) for i in range(6)],
            true_label=true_label,
            figure_title=(
                f"Image {image_id} | True: {true_label} | "
                f"Pred: {prediction['score']} ({prediction['confidence'] * 100.0:.1f}%)"
                if image_id is not None and true_label is not None
                else None
            ),
        )
        metrics = {"cam_metrics": cam_metrics}

    if out_path is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Grad-CAM could not be generated for this model",
        )

    logger.info("Grad-CAM triptych saved: %s", out_path)

    saved_name = Path(out_path).name
    return {
        "path": out_path,
        "url": f"/outputs/{saved_name}",
        "format": fmt,
        "filename": file.filename,
        "prediction": prediction,
        "probabilities": probs if fmt != "triptych" else None,
        "gradcam": {
            "pred_idx": pred_idx,
            "quantitative": (metrics or {}).get("quantitative"),
            "cam_metrics": (metrics or {}).get("cam_metrics"),
        },
    }
