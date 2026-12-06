"""Field Lab 3 — per-handle weights, argmax ownership and depth.

Run:
    GRADIO_SERVER_PORT=7863 python apps/field_ownership_app.py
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
    render_depth,
    render_weight_grid,
    render_weights_argmax,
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
    )
    weights = diag.get("weights")
    if weights is None:
        raise gr.Error("当前模式没有返回权重。")
    handles = inputs["handles"].detach().float().cpu().numpy()
    targets = inputs["targets"].detach().float().cpu().numpy()
    argmax = render_weights_argmax(weights, inputs["image"], handles, targets)
    grid = render_weight_grid(weights, inputs["image"], handles)
    depth_vis = render_depth(depth, inputs["image"])
    return argmax, grid, depth_vis, diagnostics_markdown(diag, inputs)


with gr.Blocks(title="GeoDrag Field Lab · Ownership") as demo:
    gr.Markdown(
        "# GeoDrag Field Lab · Ownership / Weights\n"
        "每个 handle 对每个像素的融合权重，以及 **argmax 归属图**。"
        "重点看：不同物体/深度层是否跟随了正确的 handle。"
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
                0.0, 15.0, value=2.0, step=0.5,
                label="depth lambda λ", info="0 = 纯空间；2 左右通常最温和。",
            )
            anchor_radius = gr.Slider(0.0, 6.0, value=0.0, step=0.5, label="anchor radius")
            depth_weight = gr.Slider(
                0.0, 8.0, value=0.0, step=0.5,
                label="absolute depth_weight", info="只对 absolute 生效。",
            )

    run_button = gr.Button("Render ownership", variant="primary")
    with gr.Row():
        argmax_img = gr.Image(type="numpy", label="argmax ownership", show_label=True)
        depth_img = gr.Image(type="numpy", label="depth", show_label=True)
    weight_grid = gr.Image(type="numpy", label="per-handle weights", show_label=True)
    out_md = gr.Markdown()

    run_button.click(
        render,
        [
            image_state, mask_state, points_state,
            mode, fusion_power, depth_lambda, anchor_radius, depth_weight,
        ],
        [argmax_img, weight_grid, depth_img, out_md],
    )

if __name__ == "__main__":
    launch_lab(demo, 7863)
