"""Shared helpers for the interactive field-visualization labs.

The field labs only load Depth Anything V2, not the diffusion model, so they
start fast and are cheap enough to run several instances side by side.

Each lab accepts:
  - an uploaded image (drawn mask via the sketch tool),
  - alternating handle/target clicks,
  - a partition mode and fusion parameters,
and renders the resulting displacement field / ownership in a different style.
"""

import os
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import gradio as gr  # noqa: E402
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from pipelines import DepthAnythingV2  # noqa: E402
from utils.drag_utils import (  # noqa: E402
    displacement_field_computation,
    render_displacement_field,
)
from utils.ui_utils import get_points, store_img, undo_points  # noqa: E402

VAE_SCALE = 8

DEPTH_CONFIGS = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
    "vitg": {"encoder": "vitg", "features": 384, "out_channels": [1536, 1536, 1536, 1536]},
}
DEPTH_CKPT = {
    "vits": "checkpoints/depth_anything_v2_vits.pth",
    "vitb": "checkpoints/depth_anything_v2_vitb.pth",
    "vitl": "checkpoints/depth_anything_v2_vitl.pth",
    "vitg": "checkpoints/depth_anything_v2_vitg.pth",
}

HANDLE_COLORS = [
    (230, 60, 60),
    (60, 120, 230),
    (40, 170, 90),
    (230, 160, 40),
    (160, 70, 210),
    (40, 180, 200),
    (240, 90, 170),
    (100, 100, 100),
    (70, 200, 120),
    (190, 120, 60),
    (80, 80, 220),
    (200, 200, 60),
]

_DEPTH_CACHE = {}
# The field labs do not use Gradio's queue (it can wedge when a browser tab
# disconnects mid-request). Serialize the actual inference in-process instead.
_COMPUTE_LOCK = threading.Lock()


# --------------------------------------------------------------------------- #
# Model / input / field computation
# --------------------------------------------------------------------------- #
def get_depth_predictor(device=None, encoder="vitl"):
    """Load (and cache) Depth Anything V2 for the field labs."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device)
    key = (str(device), encoder)
    if key not in _DEPTH_CACHE:
        ckpt = DEPTH_CKPT[encoder]
        if not Path(ckpt).exists():
            raise FileNotFoundError(
                f"depth checkpoint {ckpt} not found; run `bash download.sh model`"
            )
        model = DepthAnythingV2(**DEPTH_CONFIGS[encoder])
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        model = model.to(device).eval()
        _DEPTH_CACHE[key] = (model, device)
    return _DEPTH_CACHE[key]


def _as_rgb(image):
    image = np.asarray(image)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[-1] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def prepare_field_inputs(image, mask, points, device):
    """Convert browser inputs to latent tensors for the field computation."""
    if image is None:
        raise gr.Error("请先上传图片。")
    if mask is None:
        raise gr.Error("请先在图片上涂出可编辑区域。")
    image = _as_rgb(image)
    mask = np.asarray(mask)
    if mask.ndim == 3:
        mask = mask[..., 0]
    mask_bool = mask > 0.5
    if mask_bool.sum() == 0:
        raise gr.Error("mask 为空，请先涂出可编辑区域。")

    points = list(points) if points is not None else []
    if len(points) < 2 or len(points) % 2 != 0:
        raise gr.Error("请成对点击 handle/target（先点 handle，再点 target）。")

    image_h, image_w = image.shape[:2]
    latent_h, latent_w = image_h // VAE_SCALE, image_w // VAE_SCALE
    mask_t = cv2.resize(
        mask_bool.astype(np.float32),
        (latent_w, latent_h),
        interpolation=cv2.INTER_NEAREST,
    ) > 0.5
    if mask_t.sum() == 0:
        raise gr.Error("mask 在 latent 分辨率上为空，请画大一点。")

    pairs = np.asarray(points, dtype=np.float32).reshape(-1, 2) / float(VAE_SCALE)
    pairs[:, 0] = np.clip(np.round(pairs[:, 0]), 0, latent_w - 1)
    pairs[:, 1] = np.clip(np.round(pairs[:, 1]), 0, latent_h - 1)
    handles = torch.from_numpy(pairs[0::2].copy()).to(device)
    targets = torch.from_numpy(pairs[1::2].copy()).to(device)
    mask_t = torch.from_numpy(mask_t.astype(np.float32)).view(1, 1, latent_h, latent_w)
    mask_t = mask_t.to(device)
    return {
        "image": image,
        "mask": mask_t,
        "handles": handles,
        "targets": targets,
        "latent_h": latent_h,
        "latent_w": latent_w,
    }


def _compute_field_locked(
    image,
    mask,
    points,
    mode="fusion",
    fusion_power=2.0,
    depth_lambda=0.0,
    anchor_radius=0.0,
    depth_weight=0.0,
    scale=1.0,
):
    """Run the displacement field and return flow, diagnostics and depth map."""
    depth_predictor, device = get_depth_predictor()
    inputs = prepare_field_inputs(image, mask, points, device)
    with torch.no_grad():
        flow, diag = displacement_field_computation(
            depth_predictor,
            inputs["image"],
            inputs["mask"],
            inputs["handles"],
            inputs["targets"],
            gamma_ratio=1.0,
            upper_scale=5.0,
            lower_scale=0.0,
            alpha=1.0,
            beta=1.0,
            scale=float(scale),
            depth_weight=float(depth_weight),
            partition_mode=mode,
            fusion_power=float(fusion_power),
            fusion_eps=1e-3,
            fusion_anchor_radius=float(anchor_radius),
            fusion_depth_mode="similarity" if float(depth_lambda) > 0 else "none",
            fusion_depth_lambda=float(depth_lambda),
            fusion_depth_norm="mask",
            return_diagnostics=True,
        )
        raw_depth = depth_predictor.infer_image(
            cv2.cvtColor(inputs["image"], cv2.COLOR_RGB2BGR)
        )
    flow_np = flow.detach().float().cpu().numpy()
    depth_np = cv2.resize(
        raw_depth, (inputs["latent_w"], inputs["latent_h"]), interpolation=cv2.INTER_LINEAR
    )
    return flow_np, diag, depth_np, inputs


def compute_field(*args, **kwargs):
    """Serialize inference without using Gradio's queue machinery."""
    with _COMPUTE_LOCK:
        return _compute_field_locked(*args, **kwargs)


# --------------------------------------------------------------------------- #
# Renderers
# --------------------------------------------------------------------------- #
def _label_bar(width, text, height=34):
    bar = np.full((height, width, 3), 255, dtype=np.uint8)
    cv2.putText(
        bar, text, (10, height - 10), cv2.FONT_HERSHEY_SIMPLEX,
        0.62, (25, 25, 25), 1, cv2.LINE_AA,
    )
    return bar


def _heatmap_overlay(image, scalar, cmap, alpha=0.6, vmin=None, vmax=None):
    scalar = np.nan_to_num(scalar.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if vmin is None:
        vmin = float(scalar.min())
    if vmax is None:
        vmax = float(scalar.max())
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        vmax = vmin + 1e-6
    norm = np.clip((scalar - vmin) / (vmax - vmin), 0.0, 1.0)
    heat = (matplotlib.colormaps[cmap](norm)[..., :3] * 255).astype(np.uint8)
    return (image.astype(np.float32) * (1 - alpha) + heat * alpha).astype(np.uint8)


def _flow_px(flow, image):
    h, w = flow.shape[:2]
    image_h, image_w = image.shape[:2]
    dx = cv2.resize(flow[..., 0], (image_w, image_h), interpolation=cv2.INTER_LINEAR)
    dy = cv2.resize(flow[..., 1], (image_w, image_h), interpolation=cv2.INTER_LINEAR)
    return dx * (image_w / w), dy * (image_h / h)


def render_heatmap_arrows(flow, image, scale=1.0):
    """The same rendering used by ``app.py``: magnitude heatmap + arrows."""
    return render_displacement_field(flow, image)


def render_arrows(flow, image, scale=1.0):
    """Arrows only, no heatmap."""
    return render_displacement_field(flow, image, alpha=0.0)


def render_magnitude(flow, image, scale=1.0):
    """Motion magnitude heatmap only."""
    dx, dy = _flow_px(flow, image)
    mag = np.hypot(dx, dy)
    vmax = float(np.percentile(mag, 99.5)) if (mag > 0).any() else 1.0
    out = _heatmap_overlay(image, mag, "turbo", alpha=0.62, vmin=0.0, vmax=max(vmax, 1e-6))
    out = np.concatenate([_label_bar(out.shape[1], f"motion magnitude |flow|  (99.5% = {vmax:.1f} px)"), out], axis=0)
    return out


def render_hsv(flow, image, scale=1.0):
    """Optical-flow style HSV: hue = direction, brightness = magnitude."""
    dx, dy = _flow_px(flow, image)
    mag = np.hypot(dx, dy)
    angle = np.arctan2(dy, dx)
    hue = ((angle + np.pi) / (2 * np.pi) * 179.0).astype(np.uint8)
    vmax = float(np.percentile(mag, 99.5)) if (mag > 0).any() else 1.0
    value = np.clip(mag / max(vmax, 1e-6), 0.0, 1.0)
    hsv = np.stack([hue, np.full_like(hue, 255), (value * 255).astype(np.uint8)], axis=-1)
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    out = (image.astype(np.float32) * 0.30 + rgb.astype(np.float32) * 0.70).astype(np.uint8)
    out = np.concatenate([_label_bar(out.shape[1], "HSV flow: hue = direction, brightness = magnitude"), out], axis=0)
    return out


def render_components(flow, image, scale=1.0):
    """dx and dy as separate diverging heatmaps."""
    dx, dy = _flow_px(flow, image)
    vmax = float(max(np.percentile(np.abs(dx), 99.5), np.percentile(np.abs(dy), 99.5), 1e-6))
    dx_vis = _heatmap_overlay(image, dx, "RdBu_r", alpha=0.62, vmin=-vmax, vmax=vmax)
    dy_vis = _heatmap_overlay(image, dy, "RdBu_r", alpha=0.62, vmin=-vmax, vmax=vmax)
    dx_vis = np.concatenate([_label_bar(dx_vis.shape[1], "dx  (red = right)"), dx_vis], axis=0)
    dy_vis = np.concatenate([_label_bar(dy_vis.shape[1], "dy  (red = down)"), dy_vis], axis=0)
    return np.concatenate([dx_vis, np.full((dx_vis.shape[0], 8, 3), 255, np.uint8), dy_vis], axis=1)


def render_weights_argmax(weights, image, handles=None, targets=None, scale=None):
    """Color each pixel by the handle with the largest weight."""
    weights = weights.detach().float().cpu().numpy() if torch.is_tensor(weights) else np.asarray(weights)
    num_handles, latent_h, latent_w = weights.shape
    image_h, image_w = image.shape[:2]
    if scale is None:
        scale = image_w / float(latent_w)
    present = weights.max(axis=0) > 0
    ownership = weights.argmax(axis=0).astype(np.float32)
    ownership = cv2.resize(ownership, (image_w, image_h), interpolation=cv2.INTER_NEAREST).astype(np.int64)
    present = cv2.resize(present.astype(np.uint8), (image_w, image_h), interpolation=cv2.INTER_NEAREST) > 0

    colors = np.zeros((image_h, image_w, 3), dtype=np.uint8)
    for i in range(num_handles):
        colors[ownership == i] = HANDLE_COLORS[i % len(HANDLE_COLORS)]
    out = image.copy()
    out[present] = (
        image[present].astype(np.float32) * 0.35
        + colors[present].astype(np.float32) * 0.65
    ).astype(np.uint8)
    if handles is not None:
        out = draw_handles(out, handles, targets, scale)
    out = np.concatenate([_label_bar(out.shape[1], "argmax ownership: color = handle with the largest weight"), out], axis=0)
    return out


def render_weight_grid(weights, image, handles=None, scale=None, max_panel_width=360):
    """One turbo heatmap per handle, arranged in a grid."""
    weights = weights.detach().float().cpu().numpy() if torch.is_tensor(weights) else np.asarray(weights)
    num_handles, latent_h, latent_w = weights.shape
    image_h, image_w = image.shape[:2]
    if scale is None:
        scale = image_w / float(latent_w)
    panel_w = min(image_w, max_panel_width)
    panel_h = max(1, int(image_h * panel_w / image_w))
    panels = []
    for i in range(num_handles):
        heat = cv2.resize(weights[i], (panel_w, panel_h), interpolation=cv2.INTER_LINEAR)
        overlay = _heatmap_overlay(
            cv2.resize(image, (panel_w, panel_h)),
            np.clip(heat, 0.0, 1.0),
            "turbo",
            alpha=0.62,
            vmin=0.0,
            vmax=1.0,
        )
        if handles is not None and i < len(handles):
            hx = int(round(float(handles[i][0]) * scale * panel_w / image_w))
            hy = int(round(float(handles[i][1]) * scale * panel_h / image_h))
            cv2.circle(overlay, (hx, hy), 7, HANDLE_COLORS[i % len(HANDLE_COLORS)], -1)
            cv2.circle(overlay, (hx, hy), 10, (255, 255, 255), 2)
        label = f"handle {i}  (color: {HANDLE_COLORS[i % len(HANDLE_COLORS)]})"
        panels.append(np.concatenate([_label_bar(panel_w, label), overlay], axis=0))

    cols = min(3, num_handles) if num_handles > 1 else 1
    rows = int(np.ceil(num_handles / cols))
    panel_h_total, panel_w_total = panels[0].shape[:2]
    blank = np.full((panel_h_total, panel_w_total, 3), 255, dtype=np.uint8)
    grid_rows = []
    for r in range(rows):
        row_panels = []
        for c in range(cols):
            idx = r * cols + c
            row_panels.append(panels[idx] if idx < num_handles else blank)
        grid_rows.append(np.concatenate(row_panels, axis=1))
    return np.concatenate(grid_rows, axis=0)


def render_depth(depth, image):
    """Spectral_r depth map at the image resolution."""
    image_h, image_w = image.shape[:2]
    depth = cv2.resize(depth.astype(np.float32), (image_w, image_h), interpolation=cv2.INTER_LINEAR)
    depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
    dmin, dmax = float(depth.min()), float(depth.max())
    if dmax <= dmin:
        dmax = dmin + 1e-6
    norm = np.clip((depth - dmin) / (dmax - dmin), 0.0, 1.0)
    rgb = (matplotlib.colormaps["Spectral_r"](norm)[..., :3] * 255).astype(np.uint8)
    rgb = np.concatenate([_label_bar(image_w, "depth (Spectral_r, mask-normalized in the field)"), rgb], axis=0)
    return rgb


def draw_handles(image, handles, targets=None, scale=1.0):
    """Draw numbered handles and handle->target arrows on an RGB image."""
    canvas = image.copy()
    handles = np.asarray(handles, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.float32) if targets is not None else None
    for i, handle in enumerate(handles):
        color = HANDLE_COLORS[i % len(HANDLE_COLORS)]
        hx, hy = int(round(float(handle[0]) * scale)), int(round(float(handle[1]) * scale))
        if targets is not None and i < len(targets):
            tx, ty = int(round(float(targets[i][0]) * scale)), int(round(float(targets[i][1]) * scale))
            cv2.arrowedLine(canvas, (hx, hy), (tx, ty), color, 3, tipLength=0.25)
            cv2.circle(canvas, (tx, ty), 5, (255, 255, 255), 2)
        cv2.circle(canvas, (hx, hy), 8, color, -1)
        cv2.circle(canvas, (hx, hy), 11, (255, 255, 255), 2)
        cv2.putText(
            canvas, str(i), (hx + 10, hy - 10), cv2.FONT_HERSHEY_SIMPLEX,
            0.65, color, 2, cv2.LINE_AA,
        )
    return canvas


# --------------------------------------------------------------------------- #
# Diagnostics
# --------------------------------------------------------------------------- #
def concat_labeled(images, labels, gap=8):
    """Put images side by side, each under its own label bar."""
    labeled = []
    for image, label in zip(images, labels):
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        labeled.append(np.concatenate([_label_bar(image.shape[1], label), image], axis=0))
    height = max(item.shape[0] for item in labeled)
    padded = []
    for item in labeled:
        if item.shape[0] < height:
            item = np.concatenate(
                [item, np.full((height - item.shape[0], item.shape[1], 3), 255, np.uint8)],
                axis=0,
            )
        padded.append(item)
    pieces = []
    for i, item in enumerate(padded):
        if i:
            pieces.append(np.full((height, gap, 3), 255, np.uint8))
        pieces.append(item)
    return np.concatenate(pieces, axis=1)


def diagnostics_markdown(diag, inputs=None, title="Field diagnostics"):
    lines = [f"**{title}**"]
    if inputs is not None:
        lines.append(
            f"- latent grid: {inputs['latent_w']}×{inputs['latent_h']}  "
            f"| handles: {len(inputs['handles'])}"
        )
    lines.append(f"- partition_mode: `{diag.get('partition_mode')}`")
    residuals = diag.get("handle_residuals") or []
    if residuals:
        lines.append("- handle 位移残差（latent cells，越接近 0 越好）：")
        for i, residual in enumerate(residuals):
            lines.append(
                f"  - handle {i}: dx={residual[0]:+.3f}, dy={residual[1]:+.3f}"
            )
    if diag.get("inactive_handles"):
        lines.append(f"- inactive handles (target == handle): {diag['inactive_handles']}")
    if diag.get("zero_field_pixels"):
        lines.append(f"- zero-field pixels: {diag['zero_field_pixels']}")
    if diag.get("cancellation_pixels"):
        lines.append(f"- cancellation pixels: {diag['cancellation_pixels']}")
    if diag.get("depth_term_disabled"):
        lines.append(f"- depth gate disabled: {diag.get('depth_term_disable_reason')}")
    if diag.get("anchor_overlap_pixels"):
        lines.append(
            f"- anchor overlap pixels: {diag['anchor_overlap_pixels']} "
            f"(conflicting targets: {diag.get('anchor_conflicting_target_pixels', 0)})"
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Gradio input block / launch
# --------------------------------------------------------------------------- #
def clear_lab(length=480):
    return (
        gr.Image.update(value=None, height=length, width=length, interactive=True),
        gr.Image.update(value=None, height=length, width=length, interactive=False),
        [],
        None,
        None,
    )


def make_input_block(length=480):
    """Upload+sketch and click-points panels, wired exactly like app.py."""
    with gr.Row():
        with gr.Column():
            gr.Markdown(f"**1) 上传图片并涂 mask**")
            source = gr.Image(
                type="numpy", tool="sketch", label="Upload & draw mask",
                show_label=True, height=length, width=length,
            )
        with gr.Column():
            gr.Markdown("**2) 点击 handle / target 点对**")
            click_img = gr.Image(
                type="numpy", label="Click points (handle → target)",
                show_label=True, height=length, width=length, interactive=False,
            )

    selected_points = gr.State([])
    image_state = gr.State(None)
    mask_state = gr.State(None)

    source.change(
        store_img,
        [source],
        [image_state, selected_points, click_img, mask_state],
    )
    click_img.select(
        get_points,
        [click_img, selected_points],
        [click_img],
    )

    with gr.Row():
        undo_button = gr.Button("Undo point")
        clear_button = gr.Button("Clear")
    undo_button.click(
        undo_points,
        [image_state, mask_state],
        [click_img, selected_points],
    )
    clear_button.click(
        clear_lab,
        [gr.Number(value=length, visible=False)],
        [source, click_img, selected_points, image_state, mask_state],
    )
    return source, click_img, selected_points, image_state, mask_state


class _RootPathMiddleware:
    """Mirror of app.py's DSW gateway middleware."""

    def __init__(self, app, prefix: str):
        self.app = app
        self.prefix = prefix.rstrip("/")

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket") and self.prefix:
            scope = dict(scope)
            path = scope.get("path", "")
            if path == self.prefix or path.startswith(self.prefix + "/"):
                scope["path"] = path[len(self.prefix):] or "/"
                raw = scope.get("raw_path")
                if raw:
                    scope["raw_path"] = raw[len(self.prefix.encode()):] or b"/"
            scope["root_path"] = self.prefix
        await self.app(scope, receive, send)


def launch_lab(
    demo,
    default_port,
    preload_depth=True,
    use_queue=False,
    concurrency_count=1,
    max_size=64,
):
    from starlette.middleware import Middleware

    port = int(os.environ.get("GRADIO_SERVER_PORT", default_port))
    root_path = os.environ.get("GRADIO_ROOT_PATH", "").rstrip("/")
    if not root_path and os.environ.get("JUPYTER_NAME"):
        root_path = f"/{os.environ['JUPYTER_NAME']}/ide/proxy/{port}"
    if preload_depth:
        # Load once at startup: the first render is then fast, which avoids the
        # "click repeatedly while the model is loading" queue pile-up.
        get_depth_predictor()
    if use_queue:
        # Field labs do not use the queue by default: a disconnected browser tab
        # can wedge Gradio 3.41's single worker and show "The application is too
        # busy". Inference is serialized by _COMPUTE_LOCK instead.
        demo.queue(concurrency_count=concurrency_count, max_size=max_size)
    demo.launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=port,
        root_path=root_path,
        app_kwargs={
            "middleware": [Middleware(_RootPathMiddleware, prefix=root_path)]
        } if root_path else None,
    )
    return port
