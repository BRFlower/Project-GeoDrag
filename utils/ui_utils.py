import os
import json
import cv2
import numpy as np
import gradio as gr
from copy import deepcopy
import PIL
from PIL import Image
from PIL.ImageOps import exif_transpose
from .drag_utils import (
    run_drag,
    run_drag_compare,
    flow_magnitudes,
    flow_pixel_magnitudes,
    render_flow_overlay,
    render_image_panel,
    render_horizontal_mosaic,
    PARTITION_MODE_LABELS,
)
import matplotlib
import pickle
from pathlib import Path
import torch
from .prepare_utils import (
    prepare_input,
    prepare_models,
    save_everything,
    postprocess_output
)

def mask_image(image,
               mask,
               color=[255,0,0],
               alpha=0.5):
    """ Overlay mask on image for visualization purpose. 
    Args:
        image (H, W, 3) or (H, W): input image
        mask (H, W): mask to be overlaid
        color: the color of overlaid mask
        alpha: the transparency of the mask
    """
    out = deepcopy(image)
    img = deepcopy(image)
    img[mask == 1] = color
    out = cv2.addWeighted(img, alpha, out, 1-alpha, 0, out)
    return out

def store_img(img, length=512):
    image, mask = img["image"], np.float32(img["mask"][:, :, 0]) / 255.
    height,width,_ = image.shape
    image = Image.fromarray(image)
    image = exif_transpose(image)
    image = image.resize((length,int(length*height/width)), PIL.Image.BILINEAR)
    mask  = cv2.resize(mask, (length,int(length*height/width)), interpolation=cv2.INTER_NEAREST)
    image = np.array(image)

    if mask.sum() > 0:
        mask = np.uint8(mask > 0)
        masked_img = mask_image(image, 1 - mask, color=[0, 0, 0], alpha=0.3)
    else:
        masked_img = image.copy()
    # when new image is uploaded, `selected_points` should be empty
    return image, [], gr.Image.update(value=masked_img, interactive=True), mask

def get_points(img,
               sel_pix,
               evt: gr.SelectData):
    # collect the selected point
    sel_pix.append(evt.index)
    # draw points
    points = []
    for idx, point in enumerate(sel_pix):
        if idx % 2 == 0:
            # draw a red circle at the handle point
            cv2.circle(img, tuple(point), 10, (255, 0, 0), -1)
        else:
            # draw a blue circle at the handle point
            cv2.circle(img, tuple(point), 10, (0, 0, 255), -1)
        points.append(tuple(point))
        # draw an arrow from handle point to target point
        if len(points) == 2:
            cv2.arrowedLine(img, points[0], points[1], (255, 255, 255), 4, tipLength=0.5)
            points = []
    return img if isinstance(img, np.ndarray) else np.array(img)

def undo_points(original_image,
                mask):
    if mask.sum() > 0:
        mask = np.uint8(mask > 0)
        masked_img = mask_image(original_image, 1 - mask, color=[0, 0, 0], alpha=0.3)
    else:
        masked_img = original_image.copy()
    return masked_img, []

def clear_all(length=480):
    return gr.Image.update(value=None, height=length, width=length, interactive=True), \
        gr.Image.update(value=None, height=length, width=length, interactive=False), \
        gr.Image.update(value=None, height=length, width=length, interactive=False), \
        [], None, None
        
def save_depth_map(depth, save_dir, timestamp):
    cmap = matplotlib.colormaps.get_cmap('Spectral_r')
    raw_depth = Image.fromarray(depth.astype('uint16'))
    raw_depth.save(os.path.join(save_dir, timestamp, "row_depth.png"))

    depth = (depth - depth.min()) / (depth.max() - depth.min()) * 255.0
    depth = depth.astype(np.uint8)
    colored_depth = (cmap(depth)[:, :, :3] * 255).astype(np.uint8)
    Image.fromarray(colored_depth).save(os.path.join(save_dir, timestamp, "colored_depth.png"))

    gray_depth = Image.fromarray(depth)
    gray_depth.save(os.path.join(save_dir, timestamp, "gray_depth.png"))

DEPTH_ANYTHING_V2 = {
    'vitl': 'checkpoints/depth_anything_v2_vitl.pth'
}

def run_drag_interface(
    models,
    
    source_image,
    image_with_clicks,
    mask,
    prompt,
    points,
    
    base_model,
    unet,
    vae,
    depth_predictor,
    
    inversion_strength,
    n_inference_step,
    gamma_ratio,
    upper_scale,
    lower_scale,
    alpha,
    beta,
    eta,
    tau,
    points_scale,
    guidance_scale,
    fill_model,
    interpolation_model,
    relocation_model,
    
    lora_path,
    
    device,
    save_dir='app_results',
    
    dtype=torch.float16,
):
    cfg = {
        'base_model': base_model,
        'unet_path': unet,
        'vae_path': vae,
        'depth_predictor': {'encoder': depth_predictor, 'pretrained': DEPTH_ANYTHING_V2[depth_predictor]},
        'inversion_strength': inversion_strength,
        'n_inference_step': n_inference_step,
        'n_actual_inference_step': round(inversion_strength * n_inference_step),
        'guidance_scale': guidance_scale,
        'gamma': gamma_ratio,
        'upper_scale': upper_scale,
        'lower_scale': lower_scale,
        'alpha': alpha,
        'beta': beta,
        'eta': eta,
        'tau': tau,
        'points_scale': points_scale,
        'fill_mode': fill_model,
        'interpolation_model': interpolation_model,
        'relocation_model': relocation_model,
        'lora': None,
        'lora_configs': None,
    }
    
    # prepare input
    output=Path(save_dir)
    output.mkdir(parents=True, exist_ok=True)
    save_everything(
        cfg,
        original_image=Image.fromarray(source_image),
        dragged_image=None,
        meta_data={
            'points': points,
            'prompt': prompt,
            'mask': mask
        },
        output=output,
    )
    
    drag_model = models['drag_model']
    depth_predictor = models['depth_predictor']
    
    input = prepare_input(
        output / "original_image.png", output / "meta_data.pkl", 
        device, dtype, 
        vae_scale_factor=drag_model.vae_scale_factor,
        verbose=False)

    edited_image  = run_drag(
        drag_model,
        depth_predictor,
        model_input=input,
        configs=cfg,
        lora_path=lora_path,)
    edited_image = postprocess_output(edited_image, *input['original_image'].shape[2:])
    
    # save
    source_image = source_image.astype(np.uint8)
    image_with_clicks = image_with_clicks.astype(np.uint8)
    edited_image = edited_image.astype(np.uint8)
    
    H = source_image.shape[0]
    separator = np.ones((H, 25, 3), dtype=np.uint8) * 255  # 白条
    summary = np.concatenate([
        source_image,
        separator,
        image_with_clicks,
        separator,
        edited_image
    ], axis=1)

    Image.fromarray(summary).save(output / "summary.png")
    Image.fromarray(edited_image).save(output / "dragged_image.png")
        
    return edited_image

_COMPARE_MODES = ("absolute", "full_mask_hard", "fusion")
_COMPARE_PANEL_LABELS = {
    "absolute": "Original partition",
    "full_mask_hard": "Full-mask nearest",
    "fusion": "Full-mask inverse-square",
}
_COMPARE_PANEL_LABELS_ZH = {
    "absolute": "原始分割",
    "full_mask_hard": "全掩码最近邻",
    "fusion": "全掩码逆平方",
}


def _max_anchor_residual(diagnostics):
    residuals = diagnostics.get("handle_residuals") or []
    in_mask = diagnostics.get("handle_residual_in_mask") or []
    values = []
    for residual, flag in zip(residuals, in_mask):
        if residual is None or not flag:
            continue
        values.append(float(np.hypot(residual[0], residual[1])))
    return max(values) if values else 0.0


def _diagnostics_summary(diagnostics, flow, flow_max_pixels=None):
    flow_np = flow.detach().float().cpu().numpy() if torch.is_tensor(flow) else np.asarray(flow)
    magnitude = flow_magnitudes(flow_np)
    return {
        "mode": diagnostics.get("mode"),
        "flow_max_latent": float(magnitude.max()) if magnitude.size else 0.0,
        "flow_max_pixels": (
            float(flow_max_pixels) if flow_max_pixels is not None else None
        ),
        "flow_finite": bool(np.isfinite(flow_np).all()),
        "anchor_residual_max_in_mask": _max_anchor_residual(diagnostics),
        "weights_sum_min": diagnostics.get("weights_sum_min"),
        "weights_sum_max": diagnostics.get("weights_sum_max"),
        "zero_field_pixels": diagnostics.get("zero_field_pixels"),
        "cancellation_pixels": diagnostics.get("cancellation_pixels"),
        "mask_pixels": diagnostics.get("mask_pixels"),
        "inactive_handles": diagnostics.get("inactive_handles"),
        "per_handle_R": diagnostics.get("per_handle_R"),
        "per_handle_gamma": diagnostics.get("per_handle_gamma"),
        "per_handle_assigned_pixels": diagnostics.get("per_handle_assigned_pixels"),
    }


def run_compare_interface(
    models,

    source_image,
    image_with_clicks,
    mask,
    prompt,
    points,

    base_model,
    unet,
    vae,
    depth_predictor,

    inversion_strength,
    n_inference_step,
    gamma_ratio,
    upper_scale,
    lower_scale,
    alpha,
    beta,
    eta,
    tau,
    points_scale,
    guidance_scale,
    fill_model,
    interpolation_model,
    relocation_model,

    lora_path,

    device,
    save_dir='app_results',

    dtype=torch.float16,
):
    """Compare original partition, full-mask nearest and inverse-square.

    All three variants share the same inversion latent, depth map, mask,
    handles, targets and sampling seed. Only the multi-handle aggregation
    changes. No depth-based ownership gate is applied.
    """
    if source_image is None:
        raise ValueError("Please upload an image first.")
    if mask is None:
        raise ValueError("Please draw a mask first.")
    mask_arr = np.asarray(mask)
    if mask_arr.size == 0 or not np.isfinite(mask_arr).all():
        raise ValueError("Mask must be a finite, non-empty array.")
    if float((mask_arr > 0).sum()) <= 0.0:
        raise ValueError("The mask is empty. Please draw a non-empty mask.")
    if points is None or len(points) < 2:
        raise ValueError("Please click at least one handle/target point pair.")
    if len(points) % 2 != 0:
        raise ValueError(
            "Points must come in handle/target pairs; got an odd number of clicks."
        )
    for point in points:
        point_arr = np.asarray(point, dtype=np.float64)
        if point_arr.shape != (2,) or not np.isfinite(point_arr).all():
            raise ValueError(f"Invalid point {point!r}; expected finite (x, y).")

    cfg = {
        'base_model': base_model,
        'unet_path': unet,
        'vae_path': vae,
        'depth_predictor': {'encoder': depth_predictor, 'pretrained': DEPTH_ANYTHING_V2[depth_predictor]},
        'inversion_strength': inversion_strength,
        'n_inference_step': n_inference_step,
        'n_actual_inference_step': round(inversion_strength * n_inference_step),
        'guidance_scale': guidance_scale,
        'gamma': gamma_ratio,
        'upper_scale': upper_scale,
        'lower_scale': lower_scale,
        'alpha': alpha,
        'beta': beta,
        'eta': eta,
        'tau': tau,
        'points_scale': points_scale,
        'fill_mode': fill_model,
        'interpolation_model': interpolation_model,
        'relocation_model': relocation_model,
        'fusion_eps': 1e-6,
        'lora': None,
        'lora_configs': None,
    }

    output = Path(save_dir) / "compare"
    output.mkdir(parents=True, exist_ok=True)
    save_everything(
        cfg,
        original_image=Image.fromarray(source_image),
        dragged_image=None,
        meta_data={
            'points': points,
            'prompt': prompt,
            'mask': mask,
        },
        output=output,
    )

    drag_model = models['drag_model']
    depth_model = models['depth_predictor']

    prepared = prepare_input(
        output / "original_image.png", output / "meta_data.pkl",
        device, dtype,
        vae_scale_factor=drag_model.vae_scale_factor,
        verbose=False,
    )

    seed = 0
    result = run_drag_compare(
        drag_model,
        depth_model,
        model_input=prepared,
        configs=cfg,
        lora_path=lora_path,
        modes=_COMPARE_MODES,
        seed=seed,
        device=device,
        dtype=dtype,
    )

    original_hw = prepared['original_image'].shape[2:]
    source_hw = (int(source_image.shape[0]), int(source_image.shape[1]))
    final_images = {
        mode: postprocess_output(result['images'][mode], *original_hw)
        for mode in _COMPARE_MODES
    }

    pixel_magnitudes = {
        mode: float(
            flow_pixel_magnitudes(result['flows'][mode], source_hw).max()
        )
        for mode in _COMPARE_MODES
    }
    common_vmax = max(
        [v for v in pixel_magnitudes.values() if np.isfinite(v)] or [0.0]
    )
    if common_vmax < 0.0:
        common_vmax = 0.0

    final_panels = {
        mode: render_image_panel(
            final_images[mode], label=_COMPARE_PANEL_LABELS[mode]
        )
        for mode in _COMPARE_MODES
    }
    flow_panels = {
        mode: render_flow_overlay(
            result['flows'][mode],
            source_image,
            mask,
            max_magnitude=common_vmax,
            target_hw=source_hw,
            label=_COMPARE_PANEL_LABELS[mode],
        )
        for mode in _COMPARE_MODES
    }
    final_mosaic = render_horizontal_mosaic(
        [final_panels[mode] for mode in _COMPARE_MODES]
    )
    flow_mosaic = render_horizontal_mosaic(
        [flow_panels[mode] for mode in _COMPARE_MODES]
    )

    # Persist the real computed fields and rendered panels.
    summaries = {}
    for mode in _COMPARE_MODES:
        flow_np = result['flows'][mode].detach().float().cpu().numpy()
        np.save(output / f"flow_{mode}.npy", flow_np)
        weights = result['diagnostics'][mode].get('weights')
        if weights is not None:
            np.save(output / f"weights_{mode}.npy", weights.numpy())
        Image.fromarray(final_images[mode]).save(output / f"final_{mode}.png")
        Image.fromarray(flow_panels[mode]).save(output / f"overlay_{mode}.png")
        summaries[mode] = _diagnostics_summary(
            result['diagnostics'][mode],
            result['flows'][mode],
            flow_max_pixels=pixel_magnitudes[mode],
        )

    Image.fromarray(final_mosaic).save(output / "compare_final.png")
    Image.fromarray(flow_mosaic).save(output / "compare_overlay.png")

    absolute_flow = result['flows']['absolute'].detach().float()
    hard_flow = result['flows']['full_mask_hard'].detach().float()
    hard_vs_absolute_max = float(
        (hard_flow - absolute_flow).abs().max().item()
    ) if absolute_flow.numel() else 0.0

    summary_payload = {
        "seed": seed,
        "modes": list(_COMPARE_MODES),
        "overlay": {
            "common_scale_pixels": common_vmax,
            "component_conversion": (
                "dx * source_W / latent_W; dy * source_H / latent_H"
            ),
            "y_axis": "image y-down",
            "mask": "actual edit mask",
        },
        "hard_vs_absolute_flow_max_abs_diff": hard_vs_absolute_max,
        "diagnostics": summaries,
        "preserved": {
            "depth_formula": "(normalized_depth / depth_at_handle) ** alpha",
            "depth_clamp": [lower_scale, upper_scale],
            "gamma_formula": "gamma_ratio * 2 * R",
            "geometry": (
                "per-handle O/R/gamma from the original nearest-assignment "
                "Voronoi cell; empty cells fall back to the full-mask circle"
            ),
            "anchor_policy": (
                "inverse-square weights are one-hot at exact hit pixels "
                "(distance <= 1e-6 latent cells), ties keep earliest input order"
            ),
        },
    }
    with open(output / "compare_diagnostics.json", "w") as handle:
        json.dump(summary_payload, handle, indent=2, allow_nan=False)

    def fmt(value, digits=4):
        if value is None:
            return "n/a"
        return f"{float(value):.{digits}f}"

    rows = []
    for mode in _COMPARE_MODES:
        summary = summaries[mode]
        rows.append(
            "| {} | {} | {} | {} | {}..{} | {} |".format(
                _COMPARE_PANEL_LABELS_ZH[mode],
                fmt(summary['flow_max_latent']),
                fmt(summary['flow_max_pixels']),
                fmt(summary['anchor_residual_max_in_mask']),
                fmt(summary['weights_sum_min']),
                fmt(summary['weights_sum_max']),
                "是" if summary['flow_finite'] else "否",
            )
        )

    status = "\n".join([
        "### 对比完成",
        "",
        "三种聚合模式共享同一次 DDIM 反演 latent、同一 depth map、同一实际 "
        f"mask、同一组 handle/target 与采样种子（`{seed}`）；没有新增深度门控。",
        "",
        "叠加热图：mask 外保留原 RGB；mask 内叠加半透明 turbo 幅度热图；"
        "白色黑边箭头表示实际 dx/dy（分别按源图 W/latent W 与 H/latent H "
        "换算为图像像素，y 轴向下）；右侧竖向色标单位为图像像素。",
        "",
        "| 模式 | 最大位移 (latent) | 最大位移 (px) | mask 内最大 anchor 残差 | 权重和 | 有限 |",
        "| --- | --- | --- | --- | --- | --- |",
    ] + rows + [
        "",
        f"三种叠加热图共享色标：`{common_vmax:.4f}` 图像像素。",
        f"全掩码最近邻 vs 原始分割的最大位移差："
        f"`{hard_vs_absolute_max:.6g}` latent cell"
        "（0 表示基线场公式与 per-handle R/gamma 保持不变）。",
        "",
        "保留：深度公式 `(depth / depth_at_handle) ** alpha`、深度 clamp "
        "`[{}, {}]`、per-handle `gamma = gamma_ratio * 2 * R`，以及基线 "
        "plane-aware/depth-aware 融合公式。".format(
            lower_scale, upper_scale
        ),
    ])
    return final_mosaic, flow_mosaic, status


def store_sample(input_image, sample_save_dir, selected_points, prompt):
    sample_save_dir = Path(sample_save_dir)
    sample_save_dir.mkdir(parents=True, exist_ok=True)
    
    ori_image, mask = input_image["image"], input_image["mask"]
    
    if mask.ndim == 3:
        mask = np.float32(mask[:, :, 0]) / 255.
    else:
        mask = np.float32(mask) / 255.
        
    ori_image = Image.fromarray(ori_image)
    ori_image.save(sample_save_dir / 'original_image.png')
    
    with open(sample_save_dir / 'meta_data.pkl', "wb") as f:
        pickle.dump({
            "points": selected_points,
            "prompt": prompt,
            "mask": mask
        }, f)

def load_model(model_path, unet_path, vae_path, depthanythingv2, device, dtype):
    models = prepare_models(
        base_model=model_path,
        unet=unet_path,
        vae=vae_path,
        DepthPredictor={'encoder': depthanythingv2, 'pretrained': DEPTH_ANYTHING_V2[depthanythingv2]},
        device=device,
        dtype=dtype)
    return models
    