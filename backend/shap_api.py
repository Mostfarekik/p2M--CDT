from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any, Mapping

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from pydantic import BaseModel, Field
from PIL import Image

from auth import get_current_user
from explain_shap import save_shap_report_png, save_shap_report_png_with_metrics
from inference import run_inference
from model_loader import get_model
from preprocessing import preprocess
from utils import get_logger

logger = get_logger(__name__)

router = APIRouter(tags=["shap"])


class ShapRequest(BaseModel):
    model: str = Field(..., description="Model name: mobilenetv3 | densenet121")
    image_base64: str = Field(..., description="Base64-encoded image bytes")
    true_label: int | None = Field(None, description="Optional ground-truth label for display")
    format: str = Field("report", description="Output image: report | panels")
    image_id: int | None = Field(None, description="Optional image index for report title")
    nsamples: int = Field(20, description="SHAP nsamples (lower is faster)")
    timeout_s: float | None = Field(25.0, description="Timeout for SHAP computation in seconds (null = no timeout)")


@router.post("/shap")
def shap(
    payload: ShapRequest,
    user: Mapping[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    _ = user

    try:
        image_bytes = base64.b64decode(payload.image_base64, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid base64 image") from exc

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            pil_img = img.copy()
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid image") from exc

    loaded_model = get_model(payload.model)
    input_tensor = preprocess(pil_img)

    prediction = run_inference(loaded_model, input_tensor)

    fmt = (payload.format or "report").lower().strip()
    if fmt == "panels":
        out_path, pred_idx, err = save_shap_report_png(
            model=loaded_model,
            input_tensor=input_tensor,
            original_image=pil_img,
            nsamples=int(max(1, payload.nsamples)),
            timeout_s=payload.timeout_s,
        )
        probs = None
        shap_metrics = None
    else:
        out_path, pred_idx, probs, shap_metrics, err = save_shap_report_png_with_metrics(
            model=loaded_model,
            input_tensor=input_tensor,
            original_image=pil_img,
            class_names=[str(i) for i in range(6)],
            true_label=payload.true_label,
            nsamples=int(max(1, payload.nsamples)),
            timeout_s=payload.timeout_s,
            figure_title=(
                f"Image {payload.image_id} | True: {payload.true_label} | "
                f"Pred: {prediction['score']} ({prediction['confidence'] * 100.0:.1f}%)"
                if payload.image_id is not None and payload.true_label is not None
                else None
            ),
        )

    if out_path is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=err or "SHAP could not be generated",
        )

    filename = Path(out_path).name
    logger.info("SHAP report saved: %s", out_path)

    return {
        "path": out_path,
        "url": f"/outputs/{filename}",
        "format": fmt,
        "prediction": prediction,
        "probabilities": probs,
        "shap": {
            "pred_idx": pred_idx,
            "metrics": shap_metrics,
        },
    }


@router.post("/shap/upload")
async def shap_upload(
    model: str = Form(..., description="Model name: mobilenetv3 | densenet121"),
    file: UploadFile = File(..., description="Image file from camera/gallery"),
    format: str = Form("report", description="Output image: report | panels"),
    true_label: int | None = Form(None, description="Optional ground-truth label for display"),
    image_id: int | None = Form(None, description="Optional image index for report title"),
    nsamples: int = Form(20, description="SHAP nsamples (lower is faster)"),
    timeout_s: float | None = Form(25.0, description="Timeout for SHAP computation in seconds (null = no timeout)"),
    user: Mapping[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    _ = user

    try:
        image_bytes = await file.read()
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Could not read uploaded file") from exc

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            pil_img = img.copy()
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid image") from exc

    loaded_model = get_model(model)
    input_tensor = preprocess(pil_img)

    prediction = run_inference(loaded_model, input_tensor)

    fmt = (format or "report").lower().strip()
    if fmt == "panels":
        out_path, pred_idx, err = save_shap_report_png(
            model=loaded_model,
            input_tensor=input_tensor,
            original_image=pil_img,
            nsamples=int(max(1, nsamples)),
            timeout_s=timeout_s,
        )
        probs = None
        shap_metrics = None
    else:
        out_path, pred_idx, probs, shap_metrics, err = save_shap_report_png_with_metrics(
            model=loaded_model,
            input_tensor=input_tensor,
            original_image=pil_img,
            class_names=[str(i) for i in range(6)],
            true_label=true_label,
            nsamples=int(max(1, nsamples)),
            timeout_s=timeout_s,
            figure_title=(
                f"Image {image_id} | True: {true_label} | "
                f"Pred: {prediction['score']} ({prediction['confidence'] * 100.0:.1f}%)"
                if image_id is not None and true_label is not None
                else None
            ),
        )

    if out_path is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=err or "SHAP could not be generated",
        )

    saved_name = Path(out_path).name
    logger.info("SHAP report saved: %s", out_path)

    return {
        "path": out_path,
        "url": f"/outputs/{saved_name}",
        "format": fmt,
        "filename": file.filename,
        "prediction": prediction,
        "probabilities": probs,
        "shap": {
            "pred_idx": pred_idx,
            "metrics": shap_metrics,
        },
    }
