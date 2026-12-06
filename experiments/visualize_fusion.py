"""Visualize per-handle fusion weights and displacement fields for one case.

This script does not run the diffusion sampler; it only evaluates
``displacement_field_computation`` for several partition modes, so it is a fast
way to inspect whether distance / depth weights behave as intended.

Example:

    conda activate geodrag
    python experiments/visualize_fusion.py \
        --cfg_file_name configs/base_configs.yaml \
        --image_path datasets/DragBench/animals/JH_2023-09-14-1827-06/original_image.png \
        --meta_data_path datasets/DragBench/animals/JH_2023-09-14-1827-06/meta_data.pkl \
        --output output_smoke_exp/visualize
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import fire  # noqa: E402
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from PIL import Image  # noqa: E402

from utils import prepare_input, prepare_models  # noqa: E402
from utils.drag_utils import (  # noqa: E402
    displacement_field_computation,
    render_displacement_field,
)

MODES = {
    "absolute_dw0": {"partition_mode": "absolute", "depth_weight": 0.0},
    "absolute_dw4": {"partition_mode": "absolute", "depth_weight": 4.0},
    "full_mask_hard": {"partition_mode": "full_mask_hard", "depth_weight": 0.0},
    "fusion_p1": {"partition_mode": "fusion", "fusion_power": 1.0},
    "fusion_p2": {"partition_mode": "fusion", "fusion_power": 2.0},
    "fusion_p3": {"partition_mode": "fusion", "fusion_power": 3.0},
    "fusion_depth_l2": {
        "partition_mode": "fusion",
        "fusion_power": 2.0,
        "fusion_depth_mode": "similarity",
        "fusion_depth_lambda": 2.0,
    },
    "fusion_depth_l5": {
        "partition_mode": "fusion",
        "fusion_power": 2.0,
        "fusion_depth_mode": "similarity",
        "fusion_depth_lambda": 5.0,
    },
    "fusion_depth_l10": {
        "partition_mode": "fusion",
        "fusion_power": 2.0,
        "fusion_depth_mode": "similarity",
        "fusion_depth_lambda": 10.0,
    },
}

HANDLE_COLORS = [
    (230, 60, 60),
    (60, 120, 230),
    (40, 170, 90),
    (230, 160, 40),
    (160, 70, 210),
    (40, 180, 200),
]


def _to_rgb_uint8(image):
    image = np.asarray(image)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[-1] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def _overlay_heatmap(image, heat, alpha=0.55):
    heat_rgb = (matplotlib.colormaps["turbo"](heat)[..., :3] * 255).astype(np.uint8)
    return (image.astype(np.float32) * (1 - alpha) + heat_rgb * alpha).astype(np.uint8)


def _draw_points(image, handles, targets, scale):
    canvas = image.copy()
    for i, (handle, target) in enumerate(zip(handles, targets)):
        color = HANDLE_COLORS[i % len(HANDLE_COLORS)]
        hx, hy = int(round(float(handle[0]) * scale)), int(round(float(handle[1]) * scale))
        tx, ty = int(round(float(target[0]) * scale)), int(round(float(target[1]) * scale))
        cv2.arrowedLine(canvas, (hx, hy), (tx, ty), color, 3, tipLength=0.25)
        cv2.circle(canvas, (hx, hy), 7, color, -1)
        cv2.circle(canvas, (tx, ty), 5, (255, 255, 255), 2)
        cv2.putText(
            canvas,
            str(i),
            (hx + 8, hy - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )
    return canvas


def _save_weight_maps(image, weights, handles, out_dir, scale):
    """Save one heatmap per handle plus an argmax ownership map.

    Returns a per-handle weight summary (mean weight over the mask, over the
    Euclidean-nearest region, and the argmax ownership fraction).
    """
    weights_np = weights.detach().float().cpu().numpy()
    num_handles, latent_h, latent_w = weights_np.shape
    image_h, image_w = image.shape[:2]
    mask_present = weights_np.max(axis=0) > 0
    argmax_latent = weights_np.argmax(axis=0)
    ys, xs = np.meshgrid(
        np.arange(latent_h, dtype=np.float32),
        np.arange(latent_w, dtype=np.float32),
        indexing="ij",
    )
    grid = np.stack([xs, ys], axis=-1)
    dist = np.linalg.norm(grid[None] - handles[:, None, None, :], axis=-1)
    nearest_latent = dist.argmin(axis=0)
    mask_count = max(int(mask_present.sum()), 1)
    stats = {}
    for i in range(num_handles):
        nearest_region = (nearest_latent == i) & mask_present
        stats[i] = {
            "mean_weight_mask": float(weights_np[i][mask_present].mean())
            if mask_present.any()
            else 0.0,
            "mean_weight_nearest_region": float(
                weights_np[i][nearest_region].mean()
            )
            if nearest_region.any()
            else 0.0,
            "argmax_fraction": float((argmax_latent == i)[mask_present].sum())
            / mask_count,
        }

    for i in range(num_handles):
        heat = cv2.resize(
            weights_np[i], (image_w, image_h), interpolation=cv2.INTER_LINEAR
        )
        heat = np.clip(heat, 0.0, 1.0)
        overlay = _overlay_heatmap(image, heat)
        for j, handle in enumerate(handles):
            hx = int(round(float(handle[0]) * scale))
            hy = int(round(float(handle[1]) * scale))
            color = HANDLE_COLORS[j % len(HANDLE_COLORS)]
            cv2.circle(overlay, (hx, hy), 7 if j == i else 4, color, -1 if j == i else 2)
        Image.fromarray(overlay).save(out_dir / f"weight_handle_{i}.png")

    ownership = weights_np.argmax(axis=0).astype(np.float32)
    ownership = cv2.resize(
        ownership, (image_w, image_h), interpolation=cv2.INTER_NEAREST
    ).astype(np.int64)
    colors = np.zeros((image_h, image_w, 3), dtype=np.uint8)
    mask_present_resized = cv2.resize(
        mask_present.astype(np.uint8), (image_w, image_h), interpolation=cv2.INTER_NEAREST
    ) > 0
    for i in range(num_handles):
        colors[ownership == i] = HANDLE_COLORS[i % len(HANDLE_COLORS)]
    overlay = image.copy()
    overlay[mask_present_resized] = (
        image[mask_present_resized].astype(np.float32) * 0.35
        + colors[mask_present_resized].astype(np.float32) * 0.65
    ).astype(np.uint8)
    Image.fromarray(overlay).save(out_dir / "weight_argmax.png")
    return stats


def _dump_diagnostics(diag, out_path):
    payload = {}
    for key, value in diag.items():
        if key in ("weights", "fields"):
            continue
        payload[key] = value
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2, default=list)


def visualize(
    cfg_file_name,
    image_path,
    meta_data_path,
    output,
    device="cuda",
    type_data="float16",
    modes=",".join(MODES),
):
    """Render weight maps and flow fields for the requested variants."""
    cfg = OmegaConf.load(cfg_file_name)
    device = torch.device(device)
    dtype = getattr(torch, type_data)
    if isinstance(modes, str):
        modes = modes.split(",")
    selected = [str(m).strip() for m in modes if str(m).strip()]
    unknown = [m for m in selected if m not in MODES]
    if unknown:
        raise ValueError(f"unknown modes {unknown}; choose from {sorted(MODES)}")

    models = prepare_models(
        base_model=cfg["base_model"],
        unet=cfg["unet_path"],
        vae=cfg["vae_path"],
        DepthPredictor=cfg["depth_predictor"],
        device=device,
        dtype=dtype,
    )
    drag_model = models["drag_model"]
    depth_predictor = models["depth_predictor"]
    model_input = prepare_input(
        image_path,
        meta_data_path,
        device,
        dtype,
        vae_scale_factor=drag_model.vae_scale_factor,
        verbose=False,
    )
    scale = drag_model.vae_scale_factor
    image = _to_rgb_uint8(model_input["image"])
    handles = model_input["handle_points"].detach().float().cpu().numpy()
    targets = model_input["target_points"].detach().float().cpu().numpy()

    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_draw_points(image, handles, targets, scale)).save(
        out_dir / "points.png"
    )

    # Depth map for reference.
    raw = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    depth = depth_predictor.infer_image(raw)
    depth = cv2.resize(depth, (image.shape[1], image.shape[0]))
    depth_norm = (depth - depth.min()) / max(float(depth.max() - depth.min()), 1e-6)
    depth_vis = (matplotlib.colormaps["Spectral_r"](depth_norm)[..., :3] * 255).astype(
        np.uint8
    )
    Image.fromarray(depth_vis).save(out_dir / "depth.png")

    common = dict(
        gamma_ratio=float(cfg["gamma"]),
        upper_scale=float(cfg["upper_scale"]),
        lower_scale=float(cfg["lower_scale"]),
        alpha=float(cfg["alpha"]),
        beta=float(cfg["beta"]),
        scale=float(cfg["points_scale"]),
    )
    for name in selected:
        overrides = dict(MODES[name])
        overrides.setdefault("depth_weight", 0.0)
        flow, diag = displacement_field_computation(
            depth_predictor,
            model_input["image"],
            model_input["mask"],
            model_input["handle_points"],
            model_input["target_points"],
            return_diagnostics=True,
            **common,
            **overrides,
        )
        flow_vis = render_displacement_field(flow, model_input["image"])
        Image.fromarray(flow_vis).save(out_dir / f"flow_{name}.png")
        _dump_diagnostics(diag, out_dir / f"diagnostics_{name}.json")
        if diag["weights"] is not None:
            stats = _save_weight_maps(image, diag["weights"], handles, out_dir, scale)
            with open(out_dir / f"weight_stats_{name}.json", "w") as f:
                json.dump(stats, f, indent=2)
            for i in range(diag["weights"].shape[0]):
                (out_dir / f"weight_handle_{i}.png").replace(
                    out_dir / f"weight_{name}_handle_{i}.png"
                )
            (out_dir / "weight_argmax.png").replace(
                out_dir / f"weight_{name}_argmax.png"
            )
        print(f"[{name}] residuals={diag['handle_residuals']}")

    print(f"Wrote visualizations to {out_dir}")
    return out_dir


if __name__ == "__main__":
    fire.Fire(visualize)
