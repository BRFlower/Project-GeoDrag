"""Field Lab 4 — side-by-side comparison of absolute / fusion / fusion+depth.

Run:
    GRADIO_SERVER_PORT=7864 python apps/field_compare_app.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gradio as gr  # noqa: E402

from _common import (  # noqa: E402
    compute_field,
    concat_labeled,
    diagnostics_markdown,
    launch_lab,
    make_input_block,
    render_heatmap_arrows,
    render_hsv,
    render_weights_argmax,
)

RENDER_STYLES = ["argmax 归属", "热力图 + 箭头", "HSV 光流"]


def _render_one(style, flow, diag, inputs):
    if style == RENDER_STYLES[0]:
        handles = inputs["handles"].detach().float().cpu().numpy()
        targets = inputs["targets"].detach().float().cpu().numpy()
        return render_weights_argmax(diag["weights"], inputs["image"], handles, targets)
    if style == RENDER_STYLES[1]:
        return render_heatmap_arrows(flow, inputs["image"])
    return render_hsv(flow, inputs["image"])


def compare(
    image,
    mask,
    points,
    style,
    fusion_power,
    depth_lambda,
    anchor_radius,
):
    runs = [
        ("absolute (paper baseline)", dict(mode="absolute", fusion_power=fusion_power, depth_lambda=0.0, anchor_radius=0.0, depth_weight=0.0)),
        (f"fusion p={fusion_power:g}", dict(mode="fusion", fusion_power=fusion_power, depth_lambda=0.0, anchor_radius=anchor_radius, depth_weight=0.0)),
        (f"fusion + depth λ={depth_lambda:g}", dict(mode="fusion", fusion_power=fusion_power, depth_lambda=depth_lambda, anchor_radius=anchor_radius, depth_weight=0.0)),
    ]
    panels, labels, notes = [], [], []
    for label, kwargs in runs:
        flow, diag, _, inputs = compute_field(
            image, mask, points,
            mode=kwargs["mode"],
            fusion_power=kwargs["fusion_power"],
            depth_lambda=kwargs["depth_lambda"],
            anchor_radius=kwargs["anchor_radius"],
            depth_weight=kwargs["depth_weight"],
        )
        panels.append(_render_one(style, flow, diag, inputs))
        labels.append(label)
        notes.append(diagnostics_markdown(diag, inputs, title=label))
    comparison = concat_labeled(panels, labels)
    return comparison, "\n\n".join(notes)


with gr.Blocks(title="GeoDrag Field Lab · Compare") as demo:
    gr.Markdown(
        "# GeoDrag Field Lab · Compare Modes\n"
        "同一张图、同一组点，直接并排比较 **论文 absolute / 纯空间 fusion / fusion+depth**。"
        "这是看“不同物体是否正确归属”的最直接页面。"
    )
    _, click_img, points_state, image_state, mask_state = make_input_block()

    with gr.Accordion("Compare 参数", open=True):
        with gr.Row():
            style = gr.Radio(RENDER_STYLES, value=RENDER_STYLES[0], label="渲染方式")
            fusion_power = gr.Slider(0.5, 4.0, value=2.0, step=0.5, label="fusion power p")
            depth_lambda = gr.Slider(
                0.0, 15.0, value=2.0, step=0.5,
                label="depth lambda λ", info="只作用于第三个 panel。",
            )
            anchor_radius = gr.Slider(0.0, 6.0, value=0.0, step=0.5, label="anchor radius")

    run_button = gr.Button("Compare", variant="primary")
    out_image = gr.Image(type="numpy", label="absolute | fusion | fusion+depth", show_label=True)
    out_md = gr.Markdown()
    run_button.click(
        compare,
        [image_state, mask_state, points_state, style, fusion_power, depth_lambda, anchor_radius],
        [out_image, out_md],
    )

if __name__ == "__main__":
    launch_lab(demo, 7864)
