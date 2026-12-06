"""Field Lab 5 — all rendering styles for the same field, in one page.

Run:
    GRADIO_SERVER_PORT=7866 python apps/field_gallery_app.py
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
    render_components,
    render_depth,
    render_heatmap_arrows,
    render_hsv,
    render_magnitude,
    render_weight_grid,
    render_weights_argmax,
)


def render_all(image, mask, points, mode, fusion_power, depth_lambda, anchor_radius, depth_weight):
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
    handles = inputs["handles"].detach().float().cpu().numpy()
    targets = inputs["targets"].detach().float().cpu().numpy()
    return (
        render_heatmap_arrows(flow, inputs["image"]),
        render_hsv(flow, inputs["image"]),
        render_magnitude(flow, inputs["image"]),
        render_components(flow, inputs["image"]),
        render_weights_argmax(diag["weights"], inputs["image"], handles, targets),
        render_weight_grid(diag["weights"], inputs["image"], handles),
        render_depth(depth, inputs["image"]),
        diagnostics_markdown(diag, inputs),
    )


with gr.Blocks(title="GeoDrag Field Lab · Gallery") as demo:
    gr.Markdown(
        "# GeoDrag Field Lab · All Renders\n"
        "一次计算，同时给出 7 种渲染：热力图+箭头、HSV、幅值、dx/dy、"
        "argmax 归属、每 handle 权重、深度图。"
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
                label="depth lambda λ", info="0 = 纯空间融合。",
            )
            anchor_radius = gr.Slider(0.0, 6.0, value=0.0, step=0.5, label="anchor radius")
            depth_weight = gr.Slider(
                0.0, 8.0, value=0.0, step=0.5,
                label="absolute depth_weight", info="只对 absolute 生效。",
            )

    run_button = gr.Button("Render all", variant="primary")
    with gr.Row():
        heatmap_img = gr.Image(type="numpy", label="1. heatmap + arrows", show_label=True)
        hsv_img = gr.Image(type="numpy", label="2. HSV flow", show_label=True)
    with gr.Row():
        magnitude_img = gr.Image(type="numpy", label="3. magnitude", show_label=True)
        components_img = gr.Image(type="numpy", label="4. dx / dy", show_label=True)
    with gr.Row():
        argmax_img = gr.Image(type="numpy", label="5. argmax ownership", show_label=True)
        weight_grid_img = gr.Image(type="numpy", label="6. per-handle weights", show_label=True)
    depth_img = gr.Image(type="numpy", label="7. depth", show_label=True)
    out_md = gr.Markdown()

    run_button.click(
        render_all,
        [
            image_state, mask_state, points_state,
            mode, fusion_power, depth_lambda, anchor_radius, depth_weight,
        ],
        [
            heatmap_img, hsv_img, magnitude_img, components_img,
            argmax_img, weight_grid_img, depth_img, out_md,
        ],
    )

if __name__ == "__main__":
    launch_lab(demo, 7866)
