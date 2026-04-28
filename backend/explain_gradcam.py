from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

from model_loader import get_model
from preprocessing import preprocess
from utils import get_logger

logger = get_logger(__name__)


def _find_last_conv2d(model: nn.Module) -> tuple[str, nn.Conv2d] | None:
    last: tuple[str, nn.Conv2d] | None = None
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            last = (name, module)
    return last


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _as_rgb_224(image: Image.Image) -> Image.Image:
    img = image.copy()
    img.load()
    img = img.resize((224, 224))
    return img.convert("RGB")


def _normalize_0_1(x: torch.Tensor) -> torch.Tensor:
    x = x - x.min()
    denom = x.max().clamp_min(1e-12)
    return x / denom


def _jet_colormap(heatmap_0_1: torch.Tensor) -> Image.Image:
    """Apply a Jet-like colormap to a 2D heatmap tensor in [0,1]."""

    if heatmap_0_1.ndim != 2:
        raise ValueError("heatmap_0_1 must be a 2D tensor")

    x = heatmap_0_1.clamp(0, 1).to(torch.float32)
    r = (1.5 - (4.0 * x - 3.0).abs()).clamp(0, 1)
    g = (1.5 - (4.0 * x - 2.0).abs()).clamp(0, 1)
    b = (1.5 - (4.0 * x - 1.0).abs()).clamp(0, 1)

    rgb = torch.stack([r, g, b], dim=-1)  # [H,W,3]
    rgb_u8 = (rgb * 255.0).round().to(torch.uint8).cpu().numpy()
    return Image.fromarray(rgb_u8, mode="RGB")


def gradcam_quantitative_metrics(
    *,
    heatmap_224_0_1: torch.Tensor,
    topk: int = 5,
    thresholds: tuple[float, ...] = (0.3, 0.5, 0.7),
    grid_size: int = 14,
) -> dict[str, Any]:
    """Compute simple quantitative metrics from a Grad-CAM heatmap.

    This is model-agnostic and purely based on the Grad-CAM heatmap.
    """

    if not isinstance(heatmap_224_0_1, torch.Tensor):
        raise TypeError("heatmap_224_0_1 must be a torch.Tensor")
    if tuple(heatmap_224_0_1.shape) != (224, 224):
        raise ValueError("heatmap_224_0_1 must have shape [224,224]")

    hm = heatmap_224_0_1.detach().to(torch.float32).clamp(0, 1).cpu()
    total = float(hm.sum().item())
    mean = float(hm.mean().item())
    maxv = float(hm.max().item())
    std = float(hm.std(unbiased=False).item())

    # Center of mass
    if total > 0:
        ys = torch.arange(224, dtype=torch.float32).view(224, 1)
        xs = torch.arange(224, dtype=torch.float32).view(1, 224)
        cx = float((hm * xs).sum().item() / total)
        cy = float((hm * ys).sum().item() / total)
    else:
        cx = 111.5
        cy = 111.5

    # Top-k hotspots
    flat = hm.flatten()
    k = int(min(max(topk, 1), flat.numel()))
    vals, idxs = torch.topk(flat, k=k)
    hotspots: list[dict[str, Any]] = []
    for v, i in zip(vals.tolist(), idxs.tolist()):
        y = int(i // 224)
        x = int(i % 224)
        hotspots.append({"x": x, "y": y, "value": float(v)})

    # Fractions above thresholds + bbox
    thr_stats: dict[str, Any] = {}
    for t in thresholds:
        t_key = f"t_{t:.2f}".replace(".", "_")
        mask = hm >= float(t)
        frac = float(mask.to(torch.float32).mean().item())
        mass = float((hm * mask.to(torch.float32)).sum().item())
        mass_frac = float(mass / total) if total > 0 else 0.0
        bbox: dict[str, int] | None
        if bool(mask.any().item()):
            ys_idx, xs_idx = torch.where(mask)
            x_min = int(xs_idx.min().item())
            x_max = int(xs_idx.max().item())
            y_min = int(ys_idx.min().item())
            y_max = int(ys_idx.max().item())
            bbox = {"x_min": x_min, "x_max": x_max, "y_min": y_min, "y_max": y_max}
        else:
            bbox = None
        thr_stats[t_key] = {"pixel_fraction": frac, "mass_fraction": mass_frac, "bbox": bbox}

    # Quadrant energy (sum normalized)
    qx = 112
    qy = 112
    q1 = float(hm[:qy, :qx].sum().item())
    q2 = float(hm[:qy, qx:].sum().item())
    q3 = float(hm[qy:, :qx].sum().item())
    q4 = float(hm[qy:, qx:].sum().item())
    quad = {"top_left": q1, "top_right": q2, "bottom_left": q3, "bottom_right": q4}
    if total > 0:
        quad = {k2: float(v2 / total) for k2, v2 in quad.items()}

    # Small grid for downstream quantitative analysis (e.g., plotting)
    if grid_size >= 2:
        grid = hm.unsqueeze(0).unsqueeze(0)
        grid = F.interpolate(grid, size=(grid_size, grid_size), mode="area")
        grid_2d = grid[0, 0].tolist()
    else:
        grid_2d = []

    return {
        "summary": {"sum": total, "mean": mean, "max": maxv, "std": std},
        "center_of_mass": {"x": cx, "y": cy},
        "hotspots": hotspots,
        "thresholds": thr_stats,
        "quadrants": quad,
        "grid": {"size": grid_size, "values": grid_2d},
    }


def compute_cam_metrics(
    *,
    heatmap_0_1: torch.Tensor,
    high_threshold: float = 0.5,
    top_k_percent: float = 0.2,
) -> dict[str, Any]:
    """Compute CAM metrics (adapted from your NumPy/SciPy version).

    Input is a 224x224 heatmap in [0,1]. Output keys match your function.
    Implemented using torch only (no SciPy dependency).
    """

    if not isinstance(heatmap_0_1, torch.Tensor):
        raise TypeError("heatmap_0_1 must be a torch.Tensor")
    if tuple(heatmap_0_1.shape) != (224, 224):
        raise ValueError("heatmap_0_1 must have shape [224,224]")

    cam = heatmap_0_1.detach().to(torch.float64).clamp(0, 1).cpu()
    h, w = cam.shape
    total_pixels = int(h * w)

    mean_act = float(cam.mean().item())
    max_act = float(cam.max().item())
    std_act = float(cam.std(unbiased=False).item())

    high_t = float(high_threshold)
    high_mask = cam >= high_t
    high_area_pct = float(high_mask.sum().item() / total_pixels * 100.0)

    flat = cam.flatten()
    flat_sorted, _ = torch.sort(flat)
    n = int(flat_sorted.numel())
    cumsum = torch.cumsum(flat_sorted, dim=0)
    denom = (n * float(cumsum[-1].item())) + 1e-9
    gini = float(1.0 - 2.0 * float(cumsum.sum().item()) / denom + 1.0 / n)
    gini = float(max(0.0, min(1.0, gini)))
    gini = round(gini, 4)

    # Shannon entropy over 256-bin histogram.
    hist = torch.histc(cam.to(torch.float32), bins=256, min=0.0, max=1.0).to(torch.float64)
    hist = hist + 1e-12
    hist = hist / hist.sum()
    act_entropy = float((-(hist * torch.log(hist))).sum().item())

    # Top-k coverage
    k = max(1, int(total_pixels * float(top_k_percent)))
    topk_vals = torch.topk(flat, k=k, largest=True).values
    threshold_topk = float(topk_vals.min().item())
    topk_mask = cam >= threshold_topk
    topk_coverage_pct = float(topk_mask.sum().item() / total_pixels * 100.0)

    # Center of mass (% of width/height)
    ys = torch.arange(h, dtype=torch.float64).view(h, 1)
    xs = torch.arange(w, dtype=torch.float64).view(1, w)
    total_w = float(cam.sum().item()) + 1e-12
    cx = float((cam * xs).sum().item() / total_w / w * 100.0)
    cy = float((cam * ys).sum().item() / total_w / h * 100.0)

    # Bounding box around high-activation region (in %)
    if bool(high_mask.any().item()):
        rows = torch.any(high_mask, dim=1)
        cols = torch.any(high_mask, dim=0)
        y_idxs = torch.where(rows)[0]
        x_idxs = torch.where(cols)[0]
        y_min = int(y_idxs[0].item())
        y_max = int(y_idxs[-1].item())
        x_min = int(x_idxs[0].item())
        x_max = int(x_idxs[-1].item())
    else:
        y_min, y_max, x_min, x_max = 0, h - 1, 0, w - 1

    bbox = {
        "x_min_pct": round(x_min / w * 100.0, 2),
        "y_min_pct": round(y_min / h * 100.0, 2),
        "x_max_pct": round(x_max / w * 100.0, 2),
        "y_max_pct": round(y_max / h * 100.0, 2),
        "width_pct": round((x_max - x_min) / w * 100.0, 2),
        "height_pct": round((y_max - y_min) / h * 100.0, 2),
    }
    bbox_area_pct = float(((x_max - x_min + 1) * (y_max - y_min + 1)) / total_pixels * 100.0)

    def _verdict(metric: str, value: float) -> str:
        rules: dict[str, list[tuple[float, str]]] = {
            "high_activation_area_pct": [
                (20.0, "Focused"),
                (40.0, "Moderate"),
                (100.0, "Diffuse"),
            ],
            "gini_coefficient": [
                (0.4, "Diffuse"),
                (0.6, "Moderate"),
                (1.1, "Focused"),
            ],
            "activation_entropy": [
                (3.0, "Confident"),
                (5.0, "Moderate"),
                (99.0, "Uncertain"),
            ],
            "bbox_area_pct": [
                (30.0, "Tight"),
                (60.0, "Moderate"),
                (100.0, "Whole image"),
            ],
        }
        if metric not in rules:
            return ""
        for threshold, label in rules[metric]:
            if value <= threshold:
                return label
        return ""

    return {
        "mean_activation": round(mean_act, 4),
        "max_activation": round(max_act, 4),
        "activation_std": round(std_act, 4),
        "high_activation_area_pct": round(high_area_pct, 2),
        "gini_coefficient": gini,
        "activation_entropy": round(act_entropy, 4),
        "top_20pct_pixel_coverage": round(topk_coverage_pct, 2),
        "center_of_mass_x_pct": round(cx, 2),
        "center_of_mass_y_pct": round(cy, 2),
        "bounding_box": bbox,
        "bbox_area_pct": round(bbox_area_pct, 2),
        "verdicts": {
            "high_activation_area_pct": _verdict("high_activation_area_pct", high_area_pct),
            "gini_coefficient": _verdict("gini_coefficient", gini),
            "activation_entropy": _verdict("activation_entropy", act_entropy),
            "bbox_area_pct": _verdict("bbox_area_pct", bbox_area_pct),
        },
    }


def save_gradcam_report_png_with_metrics(
    *,
    model: nn.Module,
    input_tensor: torch.Tensor,
    original_image: Image.Image,
    class_names: list[str] | None = None,
    true_label: int | None = None,
    output_dir: str | Path | None = None,
    filename: str | None = None,
    figure_title: str | None = None,
    alpha: float = 0.45,
) -> tuple[str | None, int | None, list[float] | None, dict[str, Any] | None]:
    """Create a single PNG report like the reference screenshot.

    Includes:
      - Original
      - Grad-CAM heatmap
      - Overlay
      - Probability bar chart
      - Metrics table (from compute_cam_metrics)

    Returns: (path, pred_idx, probs, cam_metrics)
    """

    # Import lazily to avoid heavy import cost during normal inference.
    import matplotlib.pyplot as plt  # type: ignore
    import matplotlib.gridspec as gridspec  # type: ignore
    import numpy as np  # type: ignore

    pred_idx, heatmap_224 = _gradcam_heatmap_224(model=model, input_tensor=input_tensor)
    if pred_idx is None or heatmap_224 is None:
        return None, None, None, None

    # probabilities
    device = torch.device("cpu")
    model = model.to(device)
    model.eval()
    with torch.inference_mode():
        logits = model(input_tensor.to(device))
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        probs_t = torch.softmax(logits, dim=1)[0].detach().cpu().to(torch.float32)

    probs: list[float] = [float(x) for x in probs_t.tolist()]

    if class_names is None:
        class_names = [str(i) for i in range(len(probs))]

    confidence_pct = float(probs[pred_idx] * 100.0)

    base_img = _as_rgb_224(original_image)
    base_np = np.asarray(base_img).astype(np.float32) / 255.0
    heatmap_np = heatmap_224.numpy().astype(np.float32)

    # Jet-like overlay (same mapping as _jet_colormap)
    r = np.clip(1.5 - np.abs(4.0 * heatmap_np - 3.0), 0, 1)
    g = np.clip(1.5 - np.abs(4.0 * heatmap_np - 2.0), 0, 1)
    b = np.clip(1.5 - np.abs(4.0 * heatmap_np - 1.0), 0, 1)
    heat_rgb = np.stack([r, g, b], axis=-1)
    overlay = np.clip((1.0 - alpha) * base_np + alpha * heat_rgb, 0, 1)

    metrics = compute_cam_metrics(heatmap_0_1=heatmap_224)
    verdicts: dict[str, str] = metrics.get("verdicts", {}) if isinstance(metrics, dict) else {}

    correct_flag = ""
    if true_label is not None:
        correct_flag = "CORRECT" if int(true_label) == int(pred_idx) else "WRONG"

    if figure_title is None:
        left = f"True: {true_label}" if true_label is not None else ""
        right = f"Pred: {pred_idx} ({confidence_pct:.1f}%)"
        mid = " | " if left else ""
        tail = f" | {correct_flag}" if correct_flag else ""
        figure_title = f"{left}{mid}{right}{tail}".strip()

    fig = plt.figure(figsize=(22, 10), facecolor="#0f0f1a")
    fig.suptitle(figure_title, color="#2ecc71" if correct_flag == "CORRECT" else "white", fontsize=13, fontweight="bold", y=0.98)

    gs = gridspec.GridSpec(
        2,
        5,
        figure=fig,
        left=0.03,
        right=0.97,
        top=0.91,
        bottom=0.04,
        wspace=0.38,
        hspace=0.5,
    )

    # Original
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(base_np)
    ax0.set_title("Original", color="white", fontsize=10, pad=6)
    ax0.axis("off")

    # Heatmap
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.imshow(heatmap_np, cmap="jet", vmin=0, vmax=1)
    ax1.set_title("Grad-CAM Heatmap", color="white", fontsize=10, pad=6)
    ax1.axis("off")

    # Overlay
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.imshow(overlay)
    ax2.set_title("Overlay", color="white", fontsize=10, pad=6)
    ax2.axis("off")

    # Probabilities
    ax3 = fig.add_subplot(gs[0, 3:])
    ax3.set_facecolor("#0f0f1a")
    p_vals = (probs_t.numpy() * 100.0).astype(np.float32)
    colors = ["#e74c3c" if i == int(pred_idx) else "#3498db" for i in range(len(class_names))]
    bars = ax3.barh(class_names, p_vals, color=colors, edgecolor="none", height=0.55)
    for bar, v in zip(bars, p_vals.tolist()):
        ax3.text(min(v + 1.0, 97.0), bar.get_y() + bar.get_height() / 2.0, f"{v:.1f}%", va="center", ha="left", color="white", fontsize=9)
    ax3.set_xlim(0, 108)
    ax3.set_title("Class Probabilities", color="white", fontsize=10, pad=6)
    ax3.tick_params(colors="white", labelsize=9)
    for spine in ax3.spines.values():
        spine.set_visible(False)
    ax3.xaxis.set_visible(False)

    # Metrics table
    ax4 = fig.add_subplot(gs[1, :])
    ax4.set_facecolor("#0f0f1a")
    ax4.axis("off")

    m = metrics
    rows = [
        ["mean_activation", f"{m['mean_activation']:.4f}", "Average attention across the whole image", "High → broad region; Low → tight focus"],
        ["max_activation", f"{m['max_activation']:.4f}", "Peak activation value", "Should be ~1.0"],
        ["activation_std", f"{m['activation_std']:.4f}", "Contrast between hot and cold regions", "High → clearer specific focus"],
        ["high_activation_area_pct", f"{m['high_activation_area_pct']:.2f}%", "% of pixels above threshold (0.5)", verdicts.get("high_activation_area_pct", "")],
        ["gini_coefficient", f"{m['gini_coefficient']:.4f}", "Focus concentration (0=uniform, 1=single point)", verdicts.get("gini_coefficient", "")],
        ["activation_entropy", f"{m['activation_entropy']:.4f}", "Uncertainty of attention (lower=more confident)", verdicts.get("activation_entropy", "")],
        ["top_20pct_pixel_coverage", f"{m['top_20pct_pixel_coverage']:.2f}%", "Area holding top 20% activations", "Close to 20% → evenly spread"],
        ["center_of_mass (x,y)", f"({m['center_of_mass_x_pct']:.1f}%, {m['center_of_mass_y_pct']:.1f}%)", "Spatial centroid of attention", ""],
        ["bbox_area_pct", f"{m['bbox_area_pct']:.2f}%", "BBox of high-activation region (% of image)", verdicts.get("bbox_area_pct", "")],
        ["bbox x (min→max)", f"{m['bounding_box']['x_min_pct']}% → {m['bounding_box']['x_max_pct']}%", "Horizontal span of bbox", f"width = {m['bounding_box']['width_pct']}%"],
        ["bbox y (min→max)", f"{m['bounding_box']['y_min_pct']}% → {m['bounding_box']['y_max_pct']}%", "Vertical span of bbox", f"height = {m['bounding_box']['height_pct']}%"],
    ]

    col_labels = ["Metric", "Value", "What it measures", "Interpretation"]
    tbl = ax4.table(
        cellText=rows,
        colLabels=col_labels,
        cellLoc="left",
        loc="center",
        bbox=[0.0, -0.12, 1.0, 1.18],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.2)
    tbl.auto_set_column_width([0, 1, 2, 3])

    header_color = "#1a237e"
    row_colors = ["#1a1a3e", "#21213a"]

    for (r_i, c_i), cell in tbl.get_celld().items():
        cell.set_edgecolor("#333366")
        cell.set_text_props(color="white")
        if r_i == 0:
            cell.set_facecolor(header_color)
            cell.set_text_props(color="#90caf9", fontweight="bold")
        else:
            cell.set_facecolor(row_colors[(r_i - 1) % 2])

    if output_dir is None:
        output_dir_path = Path(__file__).resolve().parent / "outputs"
    else:
        output_dir_path = Path(output_dir)
    _ensure_dir(output_dir_path)

    if filename is None:
        filename = f"gradcam_report_{int(time.time() * 1000)}.png"
    if not filename.lower().endswith(".png"):
        filename += ".png"

    out_path = output_dir_path / filename
    fig.savefig(out_path, dpi=130, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    return str(out_path), int(pred_idx), probs, metrics


def _gradcam_heatmap_224(
    *,
    model: nn.Module,
    input_tensor: torch.Tensor,
) -> tuple[int, torch.Tensor] | tuple[None, None]:
    """Compute Grad-CAM heatmap (224x224) for predicted class.

    Returns:
      - pred_idx (int)
      - heatmap tensor shaped [224,224] in [0,1]

    Returns (None, None) if no Conv2d layer is found.
    """

    if not isinstance(input_tensor, torch.Tensor):
        raise TypeError("input_tensor must be a torch.Tensor")
    if tuple(input_tensor.shape) != (1, 3, 224, 224):
        raise ValueError("input_tensor must have shape [1,3,224,224]")

    last_conv = _find_last_conv2d(model)
    if last_conv is None:
        logger.warning("Grad-CAM: no Conv2d layer found in model")
        return None, None

    layer_name, conv = last_conv
    logger.info("Grad-CAM using last conv layer: %s", layer_name)

    device = torch.device("cpu")
    model = model.to(device)
    model.eval()
    x = input_tensor.to(device)

    activations: torch.Tensor | None = None
    gradients: torch.Tensor | None = None

    def _forward_hook(_module: nn.Module, _inp: Any, out: Any) -> None:
        nonlocal activations
        if isinstance(out, torch.Tensor):
            activations = out

    def _backward_hook(_module: nn.Module, _grad_input: Any, grad_output: Any) -> None:
        nonlocal gradients
        if isinstance(grad_output, (tuple, list)) and len(grad_output) > 0 and isinstance(grad_output[0], torch.Tensor):
            gradients = grad_output[0]
        elif isinstance(grad_output, torch.Tensor):
            gradients = grad_output

    forward_handle = conv.register_forward_hook(_forward_hook)
    backward_handle = conv.register_full_backward_hook(_backward_hook)

    try:
        model.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(True):
            outputs = model(x)
            if isinstance(outputs, (tuple, list)):
                outputs = outputs[0]
            if not isinstance(outputs, torch.Tensor):
                raise RuntimeError("Model output is not a tensor")

            logits = outputs
            if logits.ndim == 1:
                logits = logits.unsqueeze(0)
            if logits.ndim != 2:
                raise RuntimeError("Unexpected logits shape")

            pred_idx = int(torch.argmax(logits, dim=1).item())
            score = logits[0, pred_idx]
            score.backward()

        if activations is None or gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients")

        acts = activations.detach()  # [N,C,H,W]
        grads = gradients.detach()  # [N,C,H,W]

        weights = grads.mean(dim=(2, 3), keepdim=True)  # [N,C,1,1]
        cam = (weights * acts).sum(dim=1)  # [N,H,W]
        cam = F.relu(cam)
        cam = _normalize_0_1(cam)

        heatmap = cam[0].unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
        heatmap = F.interpolate(heatmap, size=(224, 224), mode="bilinear", align_corners=False)
        heatmap_224 = heatmap[0, 0].clamp(0, 1).cpu()

        return pred_idx, heatmap_224
    finally:
        forward_handle.remove()
        backward_handle.remove()


def _triptych_row(
    *,
    original_224: Image.Image,
    heatmap_rgb_224: Image.Image,
    overlay_224: Image.Image,
    pred_idx: int | None = None,
    true_label: int | None = None,
    title_h: int = 26,
    padding: int = 12,
) -> Image.Image:
    panel_w, panel_h = 224, 224
    row_w = (panel_w * 3) + (padding * 4)
    row_h = title_h + panel_h + padding * 2
    canvas = Image.new("RGB", (row_w, row_h), color="white")
    draw = ImageDraw.Draw(canvas)

    titles = ["Original", "Grad-CAM Heatmap", "Overlay"]
    if pred_idx is not None:
        overlay_title = f"Overlay\nPred: {pred_idx}"
        if true_label is not None:
            overlay_title += f" | True: {true_label}"
        titles[2] = overlay_title

    x0 = padding
    y0 = padding
    title_y = y0
    img_y = y0 + title_h
    panels = [original_224, heatmap_rgb_224, overlay_224]
    for i in range(3):
        x = x0 + i * (panel_w + padding)
        draw.multiline_text((x, title_y), titles[i], fill="black")
        canvas.paste(panels[i], (x, img_y))
    return canvas


def save_gradcam_triptych_png(
    *,
    model: nn.Module,
    input_tensor: torch.Tensor,
    original_image: Image.Image,
    true_label: int | None = None,
    output_dir: str | Path | None = None,
    filename: str | None = None,
) -> str | None:
    """Save a single composite PNG: Original | Heatmap | Overlay.

    Returns path, or None if no Conv2d layer is found.
    """

    pred_idx, heatmap_224 = _gradcam_heatmap_224(model=model, input_tensor=input_tensor)
    if pred_idx is None or heatmap_224 is None:
        return None

    base_img = _as_rgb_224(original_image)
    heatmap_rgb = _jet_colormap(heatmap_224)
    overlay = Image.blend(base_img, heatmap_rgb, alpha=0.4)
    triptych = _triptych_row(
        original_224=base_img,
        heatmap_rgb_224=heatmap_rgb,
        overlay_224=overlay,
        pred_idx=pred_idx,
        true_label=true_label,
    )

    if output_dir is None:
        output_dir_path = Path(__file__).resolve().parent / "outputs"
    else:
        output_dir_path = Path(output_dir)
    _ensure_dir(output_dir_path)

    if filename is None:
        filename = f"gradcam_triptych_{int(time.time() * 1000)}.png"
    if not filename.lower().endswith(".png"):
        filename += ".png"

    out_path = output_dir_path / filename
    triptych.save(out_path, format="PNG")
    return str(out_path)


def save_gradcam_triptych_png_with_metrics(
    *,
    model: nn.Module,
    input_tensor: torch.Tensor,
    original_image: Image.Image,
    true_label: int | None = None,
    output_dir: str | Path | None = None,
    filename: str | None = None,
    metrics_topk: int = 5,
    metrics_grid_size: int = 14,
) -> tuple[str | None, int | None, dict[str, Any] | None]:
    """Save triptych PNG plus return Grad-CAM prediction index + quantitative metrics."""

    pred_idx, heatmap_224 = _gradcam_heatmap_224(model=model, input_tensor=input_tensor)
    if pred_idx is None or heatmap_224 is None:
        return None, None, None

    base_img = _as_rgb_224(original_image)
    heatmap_rgb = _jet_colormap(heatmap_224)
    overlay = Image.blend(base_img, heatmap_rgb, alpha=0.4)
    triptych = _triptych_row(
        original_224=base_img,
        heatmap_rgb_224=heatmap_rgb,
        overlay_224=overlay,
        pred_idx=pred_idx,
        true_label=true_label,
    )

    metrics = {
        "quantitative": gradcam_quantitative_metrics(
            heatmap_224_0_1=heatmap_224,
            topk=metrics_topk,
            grid_size=metrics_grid_size,
        ),
        "cam_metrics": compute_cam_metrics(
            heatmap_0_1=heatmap_224,
            high_threshold=0.5,
            top_k_percent=0.2,
        ),
    }

    if output_dir is None:
        output_dir_path = Path(__file__).resolve().parent / "outputs"
    else:
        output_dir_path = Path(output_dir)
    _ensure_dir(output_dir_path)

    if filename is None:
        filename = f"gradcam_triptych_{int(time.time() * 1000)}.png"
    if not filename.lower().endswith(".png"):
        filename += ".png"

    out_path = output_dir_path / filename
    triptych.save(out_path, format="PNG")
    return str(out_path), int(pred_idx), metrics


def save_gradcam_gallery_png(
    *,
    model_name: str,
    images: list[Image.Image],
    true_labels: list[int] | None = None,
    only_correct: bool = False,
    output_dir: str | Path | None = None,
    filename: str | None = None,
    header: str | None = None,
) -> str:
    """Create a multi-row Grad-CAM gallery PNG like your example.

    Each row: Original | Heatmap | Overlay, with optional Pred/True text.
    If `only_correct=True` and `true_labels` is provided, filters rows to
    only those where Pred == True.

    Returns saved file path.
    """

    if true_labels is not None and len(true_labels) != len(images):
        raise ValueError("true_labels length must match images length")

    model = get_model(model_name)

    rows: list[Image.Image] = []
    kept = 0
    for idx, pil_image in enumerate(images):
        input_tensor = preprocess(pil_image)
        pred_idx, heatmap_224 = _gradcam_heatmap_224(model=model, input_tensor=input_tensor)
        if pred_idx is None or heatmap_224 is None:
            continue

        true_label = true_labels[idx] if true_labels is not None else None
        if only_correct and true_label is not None and int(true_label) != int(pred_idx):
            continue

        original_224 = _as_rgb_224(pil_image)
        heatmap_rgb = _jet_colormap(heatmap_224)
        overlay = Image.blend(original_224, heatmap_rgb, alpha=0.4)

        rows.append(
            _triptych_row(
                original_224=original_224,
                heatmap_rgb_224=heatmap_rgb,
                overlay_224=overlay,
                pred_idx=pred_idx,
                true_label=true_label,
            )
        )
        kept += 1

    if not rows:
        raise ValueError("No rows generated (check inputs/model/filters)")

    row_w = rows[0].size[0]
    row_h = rows[0].size[1]
    padding = 10
    header_h = 34 if header else 0
    out_h = header_h + kept * row_h + (kept + 1) * padding
    out_w = row_w + 2 * padding

    canvas = Image.new("RGB", (out_w, out_h), color="white")
    draw = ImageDraw.Draw(canvas)
    y = padding
    if header:
        draw.text((padding, y), header, fill="black")
        y += header_h

    for r in rows:
        canvas.paste(r, (padding, y))
        y += row_h + padding

    if output_dir is None:
        output_dir_path = Path(__file__).resolve().parent / "outputs"
    else:
        output_dir_path = Path(output_dir)
    _ensure_dir(output_dir_path)

    if filename is None:
        filename = f"gradcam_gallery_{int(time.time() * 1000)}.png"
    if not filename.lower().endswith(".png"):
        filename += ".png"

    out_path = output_dir_path / filename
    canvas.save(out_path, format="PNG")
    return str(out_path)


def save_gradcam_png(
    *,
    model: nn.Module,
    input_tensor: torch.Tensor,
    original_image: Image.Image,
    output_dir: str | Path | None = None,
    filename: str | None = None,
) -> str | None:
    """Compute Grad-CAM on the last convolutional layer and save an overlay PNG.

    Requirements implemented:
      - Registers forward + backward hooks
      - Computes gradients for predicted class
      - Weighted feature maps -> ReLU -> normalize
      - Resize heatmap to 224x224
      - Overlay on original image
      - Save as PNG

    Returns the file path of the saved PNG, or None if the last conv layer
    cannot be found.

    Notes:
      - CPU only
      - No gradient tracking outside the Grad-CAM section
      - Deterministic given fixed model weights + input (eval mode)
    """

    try:
        _pred_idx, heatmap_224 = _gradcam_heatmap_224(model=model, input_tensor=input_tensor)
        if heatmap_224 is None:
            return None

        heatmap_color = _jet_colormap(heatmap_224)
        base_img = _as_rgb_224(original_image)
        overlay = Image.blend(base_img, heatmap_color, alpha=0.4)

        if output_dir is None:
            output_dir_path = Path(__file__).resolve().parent / "outputs"
        else:
            output_dir_path = Path(output_dir)
        _ensure_dir(output_dir_path)

        if filename is None:
            filename = f"gradcam_{int(time.time() * 1000)}.png"
        if not filename.lower().endswith(".png"):
            filename += ".png"

        out_path = output_dir_path / filename
        overlay.save(out_path, format="PNG")
        return str(out_path)
    except Exception:
        logger.exception("Grad-CAM generation failed")
        raise


def generate_gradcam(
    *,
    pil_image: Image.Image,
    model_name: str,
    output_dir: str | Path | None = None,
    filename: str | None = None,
) -> str | None:
    """High-level Grad-CAM helper inspired by your standalone service.

    - Loads/caches the requested model via `get_model(model_name)`
    - Preprocesses the PIL image via `preprocess(...)` -> [1,3,224,224]
    - Computes/saves Grad-CAM overlay PNG

    Returns saved file path, or None if no conv layer is found.
    """

    model = get_model(model_name)
    input_tensor = preprocess(pil_image)
    return save_gradcam_png(
        model=model,
        input_tensor=input_tensor,
        original_image=pil_image,
        output_dir=output_dir,
        filename=filename,
    )


def generate_gradcam_triptych(
    *,
    pil_image: Image.Image,
    model_name: str,
    true_label: int | None = None,
    output_dir: str | Path | None = None,
    filename: str | None = None,
) -> str | None:
    """Generate a composite Grad-CAM PNG like the example: 3 panels."""

    model = get_model(model_name)
    input_tensor = preprocess(pil_image)
    return save_gradcam_triptych_png(
        model=model,
        input_tensor=input_tensor,
        original_image=pil_image,
        true_label=true_label,
        output_dir=output_dir,
        filename=filename,
    )
