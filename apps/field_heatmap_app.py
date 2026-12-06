"""Field Lab 1 — classic heatmap + arrows, plus several alternative renders.

Run:
    GRADIO_SERVER_PORT=7861 python apps/field_heatmap_app.py

No diffusion model is loaded: only Depth Anything V2 + the displacement field.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gradio as gr  # noqa: E402

from _common import (  # noqa: E402
    compute_field,
    diagnostics_markdown,
    launch_lab,
    make_input_block,
    render_arrows,
    render_components,
    render_depth,
    render_heatmap_arrows,
    render_hsv,
    render_magnitude,
)

STYLES = [
    "热力图 + 箭头（app.py 同款）",
    "HSV 光流",
    "仅箭头",
    "仅幅值热力图",
    "dx / dy 分量",
    "深度图",
]


def render(
    image,
    mask,
    points,
    mode,
    fusion_power,
    depth_lambda,
    anchor_radius,
    depth_weight,
    style,
    scale,
):
    flow, diag, depth, inputs = compute_field(
        image,
        mask,
        points,
        mode=mode,
        fusion_power=fusion_power,
        depth_lambda=depth_lambda,
        anchor_radius=anchor_radius,
        depth_weight=depth_weight,
        scale=scale,
    )
    if style == STYLES[0]:
        out = render_heatmap_arrows(flow, inputs["image"])
    elif style == STYLES[1]:
        out = render_hsv(flow, inputs["image"])
    elif style == STYLES[2]:
        out = render_arrows(flow, inputs["image"])
    elif style == STYLES[3]:
        out = render_magnitude(flow, inputs["image"])
    elif style == STYLES[4]:
        out = render_components(flow, inputs["image"])
    else:
        out = render_depth(depth, inputs["image"])
    return out, diagnostics_markdown(diag, inputs)


with gr.Blocks(title="GeoDrag Field Lab · Heatmap") as demo:
    gr.Markdown(
        "# GeoDrag Field Lab · Heatmap / Arrows\n"
        "上传图片 → 涂 mask → 依次点击 handle / target 点对。"
        "本页只计算位移场，不跑扩散生成，所以响应很快。"
    )
    _, click_img, points_state, image_state, mask_state = make_input_block()

    with gr.Accordion("Field / fusion 参数", open=True):
        with gr.Row():
            mode = gr.Radio(
                ["absolute", "full_mask_hard", "fusion"],
                value="fusion",
                label="partition_mode",
                info="absolute = 论文硬分割；fusion = 逆距离软融合。",
            )
            style = gr.Radio(STYLES, value=STYLES[0], label="渲染方式")
        with gr.Row():
            fusion_power = gr.Slider(0.5, 4.0, value=2.0, step=0.5, label="fusion power p")
            depth_lambda = gr.Slider(
                0.0, 15.0, value=0.0, step=0.5,
                label="depth lambda λ",
                info="0 = 纯空间融合；>0 开启 exp(-λ|Δdepth|) 门控。",
            )
            anchor_radius = gr.Slider(0.0, 6.0, value=0.0, step=0.5, label="anchor radius")
            depth_weight = gr.Slider(
                0.0, 8.0, value=0.0, step=0.5,
                label="absolute depth_weight",
                info="只对 absolute 生效；论文基线为 0。",
            )
            scale = gr.Slider(0.5, 1.5, value=1.0, step=0.05, label="displacement scale")

    run_button = gr.Button("Render field", variant="primary")
    out_image = gr.Image(type="numpy", label="Render", show_label=True)
    out_md = gr.Markdown()

    run_button.click(
        render,
        [
            image_state, mask_state, points_state,
            mode, fusion_power, depth_lambda, anchor_radius, depth_weight, style, scale,
        ],
        [out_image, out_md],
    )

if __name__ == "__main__":
    launch_lab(demo, 7861)
