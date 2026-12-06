"""Field Lab 2 — optical-flow style HSV rendering.

Run:
    GRADIO_SERVER_PORT=7862 python apps/field_hsv_app.py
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
    render_hsv,
)


def render(
    image,
    mask,
    points,
    mode,
    fusion_power,
    depth_lambda,
    anchor_radius,
    depth_weight,
    scale,
):
    flow, diag, _, inputs = compute_field(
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
    out = render_hsv(flow, inputs["image"])
    return out, diagnostics_markdown(diag, inputs)


with gr.Blocks(title="GeoDrag Field Lab · HSV") as demo:
    gr.Markdown(
        "# GeoDrag Field Lab · HSV Flow\n"
        "把位移向量编码成颜色：**色相 = 方向，亮度 = 幅度**。"
        "适合一眼看出不同区域往哪个方向走、哪里在反向抵消。"
    )
    gr.Markdown(
        "方向约定（图像坐标，x 向右、y 向下）：红 ≈ 向右，青 ≈ 向左，"
        "黄 ≈ 向下，蓝 ≈ 向上；黑 = 几乎不动。"
    )
    _, click_img, points_state, image_state, mask_state = make_input_block()

    with gr.Accordion("Field / fusion 参数", open=True):
        with gr.Row():
            mode = gr.Radio(
                ["absolute", "full_mask_hard", "fusion"],
                value="fusion", label="partition_mode",
            )
            fusion_power = gr.Slider(0.5, 4.0, value=2.0, step=0.5, label="fusion power p")
            depth_lambda = gr.Slider(
                0.0, 15.0, value=0.0, step=0.5,
                label="depth lambda λ", info="0 = 纯空间融合。",
            )
            anchor_radius = gr.Slider(0.0, 6.0, value=0.0, step=0.5, label="anchor radius")
            depth_weight = gr.Slider(
                0.0, 8.0, value=0.0, step=0.5,
                label="absolute depth_weight", info="只对 absolute 生效。",
            )
            scale = gr.Slider(0.5, 1.5, value=1.0, step=0.05, label="displacement scale")

    run_button = gr.Button("Render HSV flow", variant="primary")
    out_image = gr.Image(type="numpy", label="HSV flow", show_label=True)
    out_md = gr.Markdown()
    run_button.click(
        render,
        [
            image_state, mask_state, points_state,
            mode, fusion_power, depth_lambda, anchor_radius, depth_weight, scale,
        ],
        [out_image, out_md],
    )

if __name__ == "__main__":
    launch_lab(demo, 7862)
