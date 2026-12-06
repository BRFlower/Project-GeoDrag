import os
import base64
from io import BytesIO
import cv2
import numpy as np
import gradio as gr
from gradio import processing_utils
from copy import deepcopy
import PIL
from PIL import Image
from PIL.ImageOps import exif_transpose
from .drag_utils import run_drag
import matplotlib
import pickle
from pathlib import Path
import torch


def _encode_png_file_base64(image):
    """Save a PIL image as PNG via a real file, then return base64.

    Gradio 3.41's default uses ``BytesIO``; for some arrays Pillow 9.4's
    ``_encode_tile`` fallback loop never terminates, blocking the ASGI event
    loop. Saving through a real file uses ``encode_to_file`` and avoids that
    fallback while keeping the PNG base64 format Gradio's frontend expects.
    """
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".png") as handle:
        image.save(handle.name, format="PNG")
        with open(handle.name, "rb") as reader:
            data = reader.read()
    return base64.b64encode(data).decode("ascii")


def _encode_array_to_png_base64(image_array):
    image_array = np.ascontiguousarray(np.asarray(image_array))
    if image_array.ndim == 2:
        image = Image.fromarray(image_array.astype(np.uint8)).convert("RGB")
    elif image_array.shape[-1] == 4:
        image = Image.fromarray(image_array.astype(np.uint8), mode="RGBA")
    elif image_array.shape[-1] == 3:
        image = Image.fromarray(image_array.astype(np.uint8), mode="RGB")
    else:
        image = Image.fromarray(image_array.astype(np.uint8)).convert("RGB")
    return _encode_png_file_base64(image)


def _encode_pil_to_png_base64(image):
    return _encode_png_file_base64(image)


# Patch at import time; both app.py and the field labs import this module.
processing_utils.encode_array_to_base64 = _encode_array_to_png_base64
processing_utils.encode_pil_to_base64 = _encode_pil_to_png_base64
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
        [], None, None, \
        gr.Image.update(value=None)
        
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
    partition_mode,
    fusion_power,
    fusion_depth_mode,
    fusion_depth_lambda,
    depth_weight,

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
        'depth_weight': depth_weight,
        'partition_mode': partition_mode,
        'fusion_power': fusion_power,
        'fusion_eps': 1e-3,
        'fusion_anchor_radius': 0.0,
        'fusion_depth_mode': fusion_depth_mode,
        'fusion_depth_lambda': fusion_depth_lambda,
        'fusion_depth_norm': 'mask',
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

    edited_image, flow_vis = run_drag(
        drag_model,
        depth_predictor,
        model_input=input,
        configs=cfg,
        lora_path=lora_path,
        return_flow_vis=True,
    )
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
    if flow_vis is not None:
        Image.fromarray(flow_vis).save(output / "flow_field.png")

    return edited_image, flow_vis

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

_MODEL_CACHE = {}


def load_model(model_path, unet_path, vae_path, depthanythingv2, device, dtype, force=False):
    """Load models once per (paths, device, dtype) and reuse across sessions.

    Gradio's ``demo.load`` runs for every browser session. Without a cache a
    page refresh loads another full copy of the diffusion model and can OOM.
    """
    key = (
        str(model_path), str(unet_path), str(vae_path),
        str(depthanythingv2), str(device), str(dtype),
    )
    if force or key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = prepare_models(
            base_model=model_path,
            unet=unet_path,
            vae=vae_path,
            DepthPredictor={'encoder': depthanythingv2, 'pretrained': DEPTH_ANYTHING_V2[depthanythingv2]},
            device=device,
            dtype=dtype)
    return _MODEL_CACHE[key]
    