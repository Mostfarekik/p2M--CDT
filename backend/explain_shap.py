from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import concurrent.futures

import torch
import torch.nn as nn
from PIL import Image

from utils import get_logger

logger = get_logger(__name__)


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _as_rgb_224(image: Image.Image) -> Image.Image:
    img = image.copy()
    img.load()
    img = img.resize((224, 224))
    return img.convert("RGB")


def _extract_logits(model_out: Any) -> torch.Tensor:
    if isinstance(model_out, (tuple, list)):
        model_out = model_out[0]
    if not isinstance(model_out, torch.Tensor):
        raise TypeError("Model output must be a torch.Tensor")
    if model_out.ndim == 1:
        model_out = model_out.unsqueeze(0)
    if model_out.ndim != 2:
        raise ValueError("Unexpected logits shape")
    return model_out


def _select_shap_for_class(*, shap_values: Any, class_index: int, num_classes: int | None = None) -> Any:
    """Select per-class SHAP attribution from GradientExplainer output.

    SHAP can return:
      - list: shap_values[class]
      - ndarray with class dimension in different positions

    Returns an array-like expected to represent a single class, ideally shaped [1,3,224,224]
    (or something we can reshape/select down to that).
    """

    if isinstance(shap_values, list):
        if class_index >= len(shap_values):
            raise RuntimeError("SHAP returned fewer outputs than class_index")
        return shap_values[class_index]

    # Normalize to ndarray for shape inspection.
    import numpy as np  # type: ignore

    arr = np.asarray(shap_values)
    if arr.ndim < 4:
        raise RuntimeError(f"Unrecognized shap_values shape: {arr.shape}")

    # Common: [1,3,224,224,num_classes]
    if arr.ndim == 5 and arr.shape[-1] == num_classes:
        return arr[..., int(class_index)]

    # Other possible layouts seen in notebooks:
    # [num_classes,1,3,224,224]
    if arr.ndim == 5 and arr.shape[0] == num_classes:
        return arr[int(class_index), ...]

    # [1,num_classes,3,224,224]
    if arr.ndim == 5 and arr.shape[1] == num_classes:
        return arr[0, int(class_index), ...]

    # If nothing matches, return as-is and let downstream validation fail with a clear message.
    return arr


def compute_shap_metrics(*, shap_map: "Any") -> dict[str, Any]:
    """Compute quantitative metrics from a smoothed SHAP map (224x224).

    This follows your Kaggle logic (abs stats, pos/neg mass, gini, entropy, top-10%, bbox, COM, SNR).
    """

    import numpy as np  # type: ignore
    from scipy.stats import entropy as scipy_entropy  # type: ignore

    sm = np.asarray(shap_map, dtype=np.float64)
    if sm.ndim != 2:
        raise ValueError("shap_map must be 2D")
    h, w = sm.shape

    flat = sm.reshape(-1)
    abs_flat = np.abs(flat)
    pos_flat = np.clip(flat, 0, None)
    neg_flat = np.clip(-flat, 0, None)
    total_abs = float(abs_flat.sum()) + 1e-12
    n = int(flat.size)

    mean_abs = float(abs_flat.mean())
    max_pos = float(pos_flat.max())
    max_neg = float(neg_flat.max())
    std_abs = float(abs_flat.std())

    pos_mass = float(pos_flat.sum())
    neg_mass = float(neg_flat.sum())
    pos_neg_ratio = float(pos_mass / (neg_mass + 1e-12))

    # Gini (concentration)
    sorted_abs = np.sort(abs_flat)
    cumsum = np.cumsum(sorted_abs)
    denom = (n * float(cumsum[-1]) + 1e-12)
    gini = float(1.0 - 2.0 * float(cumsum.sum()) / denom + 1.0 / n)
    gini = float(max(0.0, min(1.0, gini)))

    # Top-10% mass fraction
    k = max(1, int(0.10 * n))
    top10_fraction = float(sorted_abs[-k:].sum() / total_abs)

    # Normalized entropy over abs distribution
    prob = abs_flat / total_abs
    raw_ent = float(scipy_entropy(prob + 1e-12))
    norm_ent = float(raw_ent / (np.log(n) + 1e-12))

    # SNR (p95 / p50)
    p95 = float(np.percentile(abs_flat, 95))
    p50 = float(np.percentile(abs_flat, 50))
    snr = float(p95 / (p50 + 1e-12))

    # High-activation bbox using 75th percentile threshold on abs
    threshold = float(np.percentile(abs_flat, 75))
    high_mask = np.abs(sm) >= threshold
    if bool(high_mask.any()):
        ys = np.where(np.any(high_mask, axis=1))[0]
        xs = np.where(np.any(high_mask, axis=0))[0]
        y_min, y_max = int(ys[0]), int(ys[-1])
        x_min, x_max = int(xs[0]), int(xs[-1])
    else:
        y_min, y_max, x_min, x_max = 0, h - 1, 0, w - 1

    bbox_area_pct = float((x_max - x_min + 1) * (y_max - y_min + 1) / (h * w) * 100.0)

    # Center of mass on abs weights
    weight = np.abs(sm) / total_abs
    ys_g = np.arange(h, dtype=np.float64).reshape(h, 1)
    xs_g = np.arange(w, dtype=np.float64).reshape(1, w)
    cx = float((weight * xs_g).sum() / w * 100.0)
    cy = float((weight * ys_g).sum() / h * 100.0)

    def _verdict(metric: str, value: float) -> str:
        rules: dict[str, list[tuple[float, str]]] = {
            "gini": [(0.35, "Diffuse"), (0.55, "Moderate"), (1.00, "Focused")],
            "norm_entropy": [(0.70, "Confident"), (0.85, "Moderate"), (1.00, "Uncertain")],
            "top10_fraction": [(0.40, "Low concentration"), (0.65, "Moderate"), (1.00, "High concentration")],
            "snr_p95_p50": [(5.0, "Low contrast"), (15.0, "Moderate"), (999.0, "High contrast")],
            "bbox_area_pct": [(30.0, "Tight"), (60.0, "Moderate"), (100.0, "Whole image")],
            "pos_neg_ratio": [(0.8, "Mostly contradicting"), (1.25, "Balanced"), (999.0, "Mostly supporting")],
        }
        if metric not in rules:
            return ""
        for thr, label in rules[metric]:
            if value <= thr:
                return label
        return rules[metric][-1][1]

    return {
        "mean_abs_shap": round(mean_abs, 5),
        "max_positive": round(max_pos, 5),
        "max_negative": round(max_neg, 5),
        "activation_std": round(std_abs, 5),
        "pos_mass": round(pos_mass, 4),
        "neg_mass": round(neg_mass, 4),
        "pos_neg_ratio": round(pos_neg_ratio, 4),
        "gini": round(gini, 4),
        "top10_fraction": round(top10_fraction, 4),
        "norm_entropy": round(norm_ent, 4),
        "snr_p95_p50": round(snr, 2),
        "bbox_area_pct": round(bbox_area_pct, 2),
        "center_x_pct": round(cx, 2),
        "center_y_pct": round(cy, 2),
        "bounding_box": {
            "x_min_pct": round(x_min / w * 100.0, 2),
            "y_min_pct": round(y_min / h * 100.0, 2),
            "x_max_pct": round(x_max / w * 100.0, 2),
            "y_max_pct": round(y_max / h * 100.0, 2),
            "width_pct": round((x_max - x_min) / w * 100.0, 2),
            "height_pct": round((y_max - y_min) / h * 100.0, 2),
        },
        "verdicts": {
            "gini": _verdict("gini", gini),
            "norm_entropy": _verdict("norm_entropy", norm_ent),
            "top10_fraction": _verdict("top10_fraction", top10_fraction),
            "snr_p95_p50": _verdict("snr_p95_p50", snr),
            "bbox_area_pct": _verdict("bbox_area_pct", bbox_area_pct),
            "pos_neg_ratio": _verdict("pos_neg_ratio", pos_neg_ratio),
        },
    }


def save_shap_report_png_with_metrics(
    *,
    model: nn.Module,
    input_tensor: torch.Tensor,
    original_image: Image.Image,
    class_names: list[str] | None = None,
    true_label: int | None = None,
    output_dir: str | Path | None = None,
    filename: str | None = None,
    figure_title: str | None = None,
    nsamples: int = 20,
    background_size: int = 50,
    gaussian_sigma: float = 8.0,
    timeout_s: float | None = 25.0,
) -> tuple[str | None, int | None, list[float] | None, dict[str, Any] | None, str | None]:
    """Create a Grad-CAM-style SHAP report PNG (qualitative + quantitative).

    Returns: (path, pred_idx, probs, metrics, error)
    """

    try:
        if not isinstance(input_tensor, torch.Tensor):
            raise TypeError("input_tensor must be a torch.Tensor")
        if tuple(input_tensor.shape) != (1, 3, 224, 224):
            raise ValueError("input_tensor must have shape [1,3,224,224]")

        import numpy as np  # type: ignore
        import matplotlib.pyplot as plt  # type: ignore
        import matplotlib.gridspec as gridspec  # type: ignore
        from scipy.ndimage import gaussian_filter  # type: ignore
        import shap  # type: ignore

        device = torch.device("cpu")
        model = model.to(device)
        model.eval()
        x = input_tensor.detach().to(device)

        # Prediction + probabilities
        with torch.inference_mode():
            logits = _extract_logits(model(x))
            probs_t = torch.softmax(logits, dim=1)[0].detach().cpu().to(torch.float32)
            pred_idx = int(torch.argmax(probs_t).item())

        probs: list[float] = [float(v) for v in probs_t.tolist()]
        num_classes = len(probs)
        if class_names is None:
            class_names = [str(i) for i in range(num_classes)]

        # Background [50,3,224,224] (random) in preprocessed space
        stats_mu = x.mean(dim=(0, 2, 3), keepdim=True)
        stats_sigma = x.std(dim=(0, 2, 3), keepdim=True).clamp_min(1e-6)
        background = torch.randn(background_size, 3, 224, 224, device=device) * stats_sigma + stats_mu

        explainer = shap.GradientExplainer(model, background)

        def _compute_shap() -> Any:
            return explainer.shap_values(x, nsamples=int(max(1, nsamples)))

        if timeout_s is None:
            shap_values = _compute_shap()
        else:
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            future = executor.submit(_compute_shap)
            try:
                shap_values = future.result(timeout=float(timeout_s))
            except concurrent.futures.TimeoutError as exc:
                future.cancel()
                executor.shutdown(wait=False, cancel_futures=True)
                raise TimeoutError(f"SHAP timed out after {timeout_s}s") from exc
            finally:
                if not future.cancelled() and future.done():
                    executor.shutdown(wait=True, cancel_futures=False)

        shap_pred = _select_shap_for_class(shap_values=shap_values, class_index=pred_idx, num_classes=num_classes)
        shap_arr = np.asarray(shap_pred)

        # Accept both [1,3,224,224] and [3,224,224]
        if shap_arr.ndim == 4:
            if shap_arr.shape[0] == 1 and shap_arr.shape[1] == 3:
                per_ch = shap_arr[0]
            elif shap_arr.shape[0] == 3:
                per_ch = shap_arr
            else:
                raise RuntimeError(f"Unexpected SHAP array shape: {shap_arr.shape}")
        elif shap_arr.ndim == 3 and shap_arr.shape[0] == 3:
            per_ch = shap_arr
        else:
            raise RuntimeError(f"Unexpected SHAP array shape: {shap_arr.shape}")

        shap_map = per_ch.mean(axis=0)
        shap_map = gaussian_filter(shap_map, sigma=float(gaussian_sigma))

        metrics = compute_shap_metrics(shap_map=shap_map)
        verdicts: dict[str, str] = metrics.get("verdicts", {}) if isinstance(metrics, dict) else {}

        confidence_pct = float(probs[pred_idx] * 100.0)
        correct_flag = ""
        if true_label is not None:
            correct_flag = "CORRECT" if int(true_label) == int(pred_idx) else "WRONG"

        if figure_title is None:
            left = f"True: {true_label}" if true_label is not None else ""
            right = f"Pred: {pred_idx} ({confidence_pct:.1f}%)"
            mid = " | " if left else ""
            tail = f" | {correct_flag}" if correct_flag else ""
            figure_title = f"{left}{mid}{right}{tail}".strip()

        base_img = _as_rgb_224(original_image)
        base_np = np.asarray(base_img).astype(np.float32) / 255.0

        full = shap_map
        positive_map = np.clip(full, 0, None)
        negative_map = np.clip(-full, 0, None)

        vmax = float(np.percentile(np.abs(full), 99)) if np.size(full) else 1.0
        if vmax <= 0:
            vmax = 1.0

        fig = plt.figure(figsize=(22, 10), facecolor="#0f0f1a")
        fig.suptitle(
            figure_title,
            color="#2ecc71" if correct_flag == "CORRECT" else ("#e74c3c" if correct_flag == "WRONG" else "white"),
            fontsize=13,
            fontweight="bold",
            y=0.98,
        )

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

        ax0 = fig.add_subplot(gs[0, 0])
        ax0.imshow(base_np)
        ax0.set_title("Original", color="white", fontsize=10, pad=6)
        ax0.axis("off")

        ax1 = fig.add_subplot(gs[0, 1])
        im1 = ax1.imshow(full, cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="bilinear")
        ax1.set_title("SHAP Map", color="white", fontsize=10, pad=6)
        ax1.axis("off")
        cb1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
        cb1.ax.yaxis.set_tick_params(color="white")
        plt.setp(cb1.ax.yaxis.get_ticklabels(), color="white", fontsize=7)

        ax2 = fig.add_subplot(gs[0, 2])
        ax2.imshow(base_np)
        im2 = ax2.imshow(positive_map, cmap="Reds", vmin=0, vmax=vmax, alpha=0.75, interpolation="bilinear")
        ax2.set_title("Positive (supports)", color="#ff8a80", fontsize=10, pad=6)
        ax2.axis("off")
        cb2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
        cb2.ax.yaxis.set_tick_params(color="white")
        plt.setp(cb2.ax.yaxis.get_ticklabels(), color="white", fontsize=7)

        ax3 = fig.add_subplot(gs[0, 3])
        ax3.imshow(base_np)
        im3 = ax3.imshow(negative_map, cmap="Blues", vmin=0, vmax=vmax, alpha=0.75, interpolation="bilinear")
        ax3.set_title("Negative (contradicts)", color="#82b1ff", fontsize=10, pad=6)
        ax3.axis("off")
        cb3 = fig.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)
        cb3.ax.yaxis.set_tick_params(color="white")
        plt.setp(cb3.ax.yaxis.get_ticklabels(), color="white", fontsize=7)

        ax4 = fig.add_subplot(gs[0, 4])
        ax4.set_facecolor("#0f0f1a")
        p_vals = (probs_t.numpy() * 100.0).astype(np.float32)
        colors = ["#e74c3c" if i == int(pred_idx) else "#3498db" for i in range(len(class_names))]
        bars = ax4.barh(class_names, p_vals, color=colors, edgecolor="none", height=0.55)
        for bar, v in zip(bars, p_vals.tolist()):
            ax4.text(min(v + 1.0, 97.0), bar.get_y() + bar.get_height() / 2.0, f"{v:.1f}%", va="center", ha="left", color="white", fontsize=9)
        ax4.set_xlim(0, 108)
        ax4.set_title("Class Probabilities", color="white", fontsize=10, pad=6)
        ax4.tick_params(colors="white", labelsize=9)
        for spine in ax4.spines.values():
            spine.set_visible(False)
        ax4.xaxis.set_visible(False)

        ax5 = fig.add_subplot(gs[1, :])
        ax5.set_facecolor("#0f0f1a")
        ax5.axis("off")

        m = metrics
        bb = m.get("bounding_box", {}) if isinstance(m, dict) else {}
        rows = [
            ["mean_abs_shap", f"{m['mean_abs_shap']:.5f}", "Average |SHAP| across pixels", "Higher → stronger overall reaction"],
            ["max_positive", f"{m['max_positive']:.5f}", "Strongest supporting pixel", "High → decisive support exists"],
            ["max_negative", f"{m['max_negative']:.5f}", "Strongest contradicting pixel", "High → strong contradiction exists"],
            ["activation_std", f"{m['activation_std']:.5f}", "Contrast between hot/cold", "High → sharper, specific focus"],
            ["pos_neg_ratio", f"{m['pos_neg_ratio']:.4f}", "Support vs contradiction mass", verdicts.get("pos_neg_ratio", "")],
            ["gini", f"{m['gini']:.4f}", "Concentration (0=uniform, 1=point)", verdicts.get("gini", "")],
            ["top10_fraction", f"{m['top10_fraction']:.4f}", "|SHAP| mass in top 10% pixels", verdicts.get("top10_fraction", "")],
            ["norm_entropy", f"{m['norm_entropy']:.4f}", "Spread of |SHAP| (0 focused, 1 diffuse)", verdicts.get("norm_entropy", "")],
            ["snr_p95_p50", f"{m['snr_p95_p50']:.2f}", "Peak-to-background ratio", verdicts.get("snr_p95_p50", "")],
            ["bbox_area_pct", f"{m['bbox_area_pct']:.2f}%", "High-|SHAP| bbox as % of image", verdicts.get("bbox_area_pct", "")],
            ["center_of_mass (x,y)", f"({m['center_x_pct']:.1f}%, {m['center_y_pct']:.1f}%)", "Centroid of |SHAP| attention", ""],
            ["bbox x (min→max)", f"{bb.get('x_min_pct')}% → {bb.get('x_max_pct')}%", "Horizontal bbox span", f"width = {bb.get('width_pct')}%"],
            ["bbox y (min→max)", f"{bb.get('y_min_pct')}% → {bb.get('y_max_pct')}%", "Vertical bbox span", f"height = {bb.get('height_pct')}%"],
        ]

        col_labels = ["Metric", "Value", "What it measures", "Interpretation"]
        tbl = ax5.table(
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
            filename = f"shap_report_{int(time.time() * 1000)}.png"
        if not filename.lower().endswith(".png"):
            filename += ".png"

        out_path = output_dir_path / filename
        fig.savefig(out_path, dpi=130, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)

        return str(out_path), int(pred_idx), probs, metrics, None

    except Exception as exc:  # noqa: BLE001
        logger.exception("SHAP report generation failed")
        return None, None, None, None, f"shap_error: {type(exc).__name__}: {exc}"


def save_shap_report_png(
    *,
    model: nn.Module,
    input_tensor: torch.Tensor,
    original_image: Image.Image,
    output_dir: str | Path | None = None,
    filename: str | None = None,
    nsamples: int = 50,
    background_size: int = 50,
    gaussian_sigma: float = 8.0,
    timeout_s: float | None = 25.0,
) -> tuple[str | None, int | None, str | None]:
    """Generate a 4-panel SHAP report PNG using SHAP GradientExplainer.

    Requirements implemented:
      1) Background tensor shape: [50,3,224,224] (random; matched to input stats)
      2) Compute shap_values
      3) Select predicted class
      4) Average across channels
      5) gaussian_filter(sigma=8)
      6) 4-panel matplotlib figure (original, full, positive, negative)
      7) Save PNG

    Returns:
      (path, pred_idx, error)

    Notes:
      - CPU only.
      - Lazy imports for shap/matplotlib/scipy.
      - Defensive try/except returns safe error string.
    """

    try:
        if not isinstance(input_tensor, torch.Tensor):
            raise TypeError("input_tensor must be a torch.Tensor")
        if tuple(input_tensor.shape) != (1, 3, 224, 224):
            raise ValueError("input_tensor must have shape [1,3,224,224]")

        # Lazy imports to reduce startup cost and avoid import-time crashes.
        import numpy as np  # type: ignore
        import matplotlib.pyplot as plt  # type: ignore
        from scipy.ndimage import gaussian_filter  # type: ignore
        import shap  # type: ignore

        device = torch.device("cpu")
        model = model.to(device)
        model.eval()
        x = input_tensor.detach().to(device)

        # Step 3: predicted class (compute first so we can select it later)
        with torch.inference_mode():
            logits = _extract_logits(model(x))
            probs_t = torch.softmax(logits, dim=1)[0]
            pred_idx = int(torch.argmax(probs_t).item())

        # Step 1: background tensor [50,3,224,224]
        # Use random normal matched to input stats to stay in the same (preprocessed) space.
        stats_mu = x.mean(dim=(0, 2, 3), keepdim=True)
        stats_sigma = x.std(dim=(0, 2, 3), keepdim=True).clamp_min(1e-6)
        background = torch.randn(background_size, 3, 224, 224, device=device) * stats_sigma + stats_mu

        # Step 2: compute shap_values via GradientExplainer
        # Keep nsamples small to reduce runtime.
        explainer = shap.GradientExplainer(model, background)

        # SHAP may be slow; optionally enforce a timeout to avoid hanging the server.
        def _compute_shap() -> Any:
            return explainer.shap_values(x, nsamples=int(max(1, nsamples)))

        if timeout_s is None:
            shap_values = _compute_shap()
        else:
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            future = executor.submit(_compute_shap)
            try:
                shap_values = future.result(timeout=float(timeout_s))
            except concurrent.futures.TimeoutError as exc:
                # Best-effort: we cannot reliably kill a running SHAP computation thread.
                # But we *must* return control to the caller.
                future.cancel()
                executor.shutdown(wait=False, cancel_futures=True)
                raise TimeoutError(f"SHAP timed out after {timeout_s}s") from exc
            finally:
                # Normal path: wait for clean shutdown.
                if not future.cancelled() and future.done():
                    executor.shutdown(wait=True, cancel_futures=False)

        # Step 3: select predicted class (robust to different SHAP output layouts)
        shap_pred = _select_shap_for_class(shap_values=shap_values, class_index=pred_idx, num_classes=int(probs_t.shape[0]))
        shap_arr = np.asarray(shap_pred)

        # Accept both [1,3,224,224] and [3,224,224]
        if shap_arr.ndim == 4:
            if shap_arr.shape[0] == 1 and shap_arr.shape[1] == 3:
                per_ch = shap_arr[0]
            elif shap_arr.shape[0] == 3:
                per_ch = shap_arr
            else:
                raise RuntimeError(f"Unexpected SHAP array shape: {shap_arr.shape}")
        elif shap_arr.ndim == 3 and shap_arr.shape[0] == 3:
            per_ch = shap_arr
        else:
            raise RuntimeError(f"Unexpected SHAP array shape: {shap_arr.shape}")

        # Step 4: average across channels -> [224,224]
        shap_map = per_ch.mean(axis=0)

        # Step 5: gaussian filter
        shap_map = gaussian_filter(shap_map, sigma=float(gaussian_sigma))

        # Step 6: 4-panel figure
        base_img = _as_rgb_224(original_image)
        base_np = np.asarray(base_img).astype(np.float32) / 255.0

        full = shap_map
        pos = np.clip(full, 0, None)
        neg = np.clip(full, None, 0)

        vmax_full = float(np.max(np.abs(full))) if np.size(full) else 1.0
        if vmax_full <= 0:
            vmax_full = 1.0

        vmax_pos = float(pos.max()) if np.size(pos) else 1.0
        vmax_pos = vmax_pos if vmax_pos > 0 else 1.0

        vmax_neg = float((-neg).max()) if np.size(neg) else 1.0
        vmax_neg = vmax_neg if vmax_neg > 0 else 1.0

        fig, axes = plt.subplots(1, 4, figsize=(18, 4.8), constrained_layout=True)

        axes[0].imshow(base_np)
        axes[0].set_title("Original")
        axes[0].axis("off")

        im1 = axes[1].imshow(full, cmap="RdBu_r", vmin=-vmax_full, vmax=vmax_full)
        axes[1].set_title("Full SHAP")
        axes[1].axis("off")
        fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

        im2 = axes[2].imshow(pos, cmap="Reds", vmin=0, vmax=vmax_pos)
        axes[2].set_title("Positive")
        axes[2].axis("off")
        fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

        im3 = axes[3].imshow(-neg, cmap="Blues", vmin=0, vmax=vmax_neg)
        axes[3].set_title("Negative")
        axes[3].axis("off")
        fig.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)

        # Step 7: save PNG
        if output_dir is None:
            output_dir_path = Path(__file__).resolve().parent / "outputs"
        else:
            output_dir_path = Path(output_dir)
        _ensure_dir(output_dir_path)

        if filename is None:
            filename = f"shap_report_{int(time.time() * 1000)}.png"
        if not filename.lower().endswith(".png"):
            filename += ".png"

        out_path = output_dir_path / filename
        fig.savefig(out_path, dpi=140, bbox_inches="tight")
        plt.close(fig)

        return str(out_path), pred_idx, None

    except Exception as exc:  # noqa: BLE001
        logger.exception("SHAP report generation failed")
        return None, None, f"shap_error: {type(exc).__name__}: {exc}"
