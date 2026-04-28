from __future__ import annotations

from PIL import Image
from fastapi import HTTPException, status
import torch
from torchvision.transforms import functional as F


_IMAGE_SIZE = (224, 224)
_MEAN = [0.485, 0.456, 0.406]
_STD = [0.229, 0.224, 0.225]


def preprocess(image: Image.Image) -> torch.Tensor:
    """Preprocess a PIL image into a normalized tensor.

    Input: PIL Image
    Output: torch.Tensor of shape [1, 3, 224, 224]

    Pipeline (exact):
      1) Resize to (224,224)
      2) Convert to grayscale
      3) Convert to 3 channels (repeat)
      4) Convert to tensor
      5) Normalize with ImageNet mean/std
    """

    if not isinstance(image, Image.Image):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid image",
        )

    try:
        # Force loading to catch truncated/corrupt images early.
        image.load()
        w, h = image.size
        if w <= 0 or h <= 0:
            raise ValueError("Invalid image size")

        img = image.resize(_IMAGE_SIZE)
        img = img.convert("L")
        img = img.convert("RGB")

        tensor = F.to_tensor(img)
        tensor = F.normalize(tensor, mean=_MEAN, std=_STD)
        tensor = tensor.unsqueeze(0)

        if tensor.shape != (1, 3, 224, 224):
            raise ValueError(f"Unexpected tensor shape: {tuple(tensor.shape)}")

        return tensor
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid image",
        ) from exc
