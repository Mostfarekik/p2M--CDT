from __future__ import annotations

import asyncio
import io
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.staticfiles import StaticFiles
from PIL import Image
from starlette.concurrency import run_in_threadpool

from auth import router as auth_router
from auth import require_current_user
from config import get_settings
from explain_gradcam import save_gradcam_report_png_with_metrics
from explain_shap import save_shap_report_png_with_metrics
from gradcam_api import router as gradcam_router
from shap_api import router as shap_router
from inference import router as inference_router
from inference import run_inference
from utils import configure_logging, health_router
from model_loader import get_model
from preprocessing import preprocess
from utils import get_logger

logger = get_logger(__name__)

_VALID_MODELS = {"mobilenetv3", "densenet121"}
_VALID_EXPLAIN = {"none", "gradcam", "shap", "both"}


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.LOG_LEVEL)

    app = FastAPI(title=settings.APP_NAME)

    outputs_dir = Path(__file__).resolve().parent / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/outputs", StaticFiles(directory=str(outputs_dir)), name="outputs")

    app.include_router(health_router)
    app.include_router(auth_router)
    app.include_router(inference_router)
    app.include_router(gradcam_router)
    app.include_router(shap_router)

    @app.post("/analyze")
    async def analyze(
        image: UploadFile = File(..., description="Image file"),
        model: str = Form(..., description="mobilenetv3 | densenet121"),
        explain: str = Form(..., description="none | gradcam | shap | both"),
        user=Depends(require_current_user),
    ) -> dict[str, object]:
        _ = user

        model_name = (model or "").strip().lower()
        explain_mode = (explain or "").strip().lower()
        if model_name not in _VALID_MODELS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid model. Supported: {sorted(_VALID_MODELS)}",
            )
        if explain_mode not in _VALID_EXPLAIN:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid explain. Supported: {sorted(_VALID_EXPLAIN)}",
            )

        try:
            image_bytes = await image.read()
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Could not read uploaded image",
            ) from exc

        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                pil_img = img.copy()
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid image",
            ) from exc

        try:
            loaded_model = await run_in_threadpool(get_model, model_name)
            input_tensor = await run_in_threadpool(preprocess, pil_img)
            prediction = await run_in_threadpool(run_inference, loaded_model, input_tensor)
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Analyze failed during inference")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Inference failed",
            ) from exc

        want_gradcam = explain_mode in {"gradcam", "both"}
        want_shap = explain_mode in {"shap", "both"}

        gradcam_url: str | None = None
        shap_url: str | None = None

        async def _run_gradcam() -> str | None:
            try:
                out_path, _pred_idx, _probs, _cam_metrics = await run_in_threadpool(
                    lambda: save_gradcam_report_png_with_metrics(
                        model=loaded_model,
                        input_tensor=input_tensor,
                        original_image=pil_img,
                        class_names=[str(i) for i in range(6)],
                        true_label=None,
                        figure_title=None,
                    )
                )
                if out_path is None:
                    return None
                return f"/outputs/{Path(out_path).name}"
            except Exception:
                logger.exception("Grad-CAM generation failed")
                return None

        async def _run_shap() -> str | None:
            try:
                out_path, _pred_idx, _probs, _metrics, _err = await run_in_threadpool(
                    lambda: save_shap_report_png_with_metrics(
                        model=loaded_model,
                        input_tensor=input_tensor,
                        original_image=pil_img,
                        class_names=[str(i) for i in range(6)],
                        true_label=None,
                        nsamples=20,
                        timeout_s=25.0,
                    )
                )
                if out_path is None:
                    return None
                return f"/outputs/{Path(out_path).name}"
            except Exception:
                logger.exception("SHAP generation failed")
                return None

        if want_gradcam and want_shap:
            gradcam_url, shap_url = await asyncio.gather(_run_gradcam(), _run_shap())
        elif want_gradcam:
            gradcam_url = await _run_gradcam()
        elif want_shap:
            shap_url = await _run_shap()

        return {
            "score": int(prediction["score"]),
            "class_name": str(prediction["class_name"]),
            "confidence": float(prediction["confidence"]),
            "model_used": model_name,
            "gradcam_url": gradcam_url,
            "shap_url": shap_url,
        }

    return app


app = create_app()
