"""Synthetic / compile / app-callback / optional GPU tests for Compare.

Run with the official GeoDrag environment:

    /root/miniconda3/envs/geodrag/bin/python scripts/sanity_compare.py
    /root/miniconda3/envs/geodrag/bin/python scripts/sanity_compare.py --gpu-smoke

The synthetic tests use a deterministic fake depth predictor; no model files
are touched or written.
"""

import argparse
import importlib.util
import os
import subprocess
import sys
import tempfile
import traceback

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.drag_utils import (  # noqa: E402
    PARTITION_MODES,
    displacement_field_computation,
    flow_magnitudes,
    render_flow_preview,
    render_horizontal_mosaic,
    render_image_panel,
)


class FakeDepth:
    """Deterministic stand-in for Depth Anything V2."""

    def __init__(self, mode="ramp"):
        self.mode = mode

    def infer_image(self, bgr):
        height, width = bgr.shape[:2]
        if self.mode == "constant":
            return np.full((height, width), 0.5, dtype=np.float32)
        ramp = np.linspace(0.0, 1.0, width, dtype=np.float32)
        return np.tile(ramp[None, :], (height, 1))


def make_source(height=128, width=128):
    yy, xx = np.mgrid[0:height, 0:width]
    image = np.stack(
        [
            (xx / max(width - 1, 1) * 255).astype(np.uint8),
            (yy / max(height - 1, 1) * 255).astype(np.uint8),
            np.full((height, width), 128, dtype=np.uint8),
        ],
        axis=-1,
    )
    return image


def make_mask(latent_h=16, latent_w=16, region=None):
    mask = torch.zeros(1, 1, latent_h, latent_w, dtype=torch.float32)
    if region is None:
        mask[:] = 1.0
    else:
        y0, y1, x0, x1 = region
        mask[:, :, y0:y1, x0:x1] = 1.0
    return mask


def compute(mode, mask, handles, targets, depth_mode="ramp", **overrides):
    defaults = dict(
        gamma_ratio=1.0,
        upper_scale=5.0,
        lower_scale=0.0,
        alpha=1.0,
        beta=1.0,
        scale=1.0,
        partition_mode=mode,
        return_diagnostics=True,
    )
    defaults.update(overrides)
    return displacement_field_computation(
        FakeDepth(depth_mode),
        make_source(),
        mask,
        torch.tensor(handles, dtype=torch.float32),
        torch.tensor(targets, dtype=torch.float32),
        **defaults,
    )


def assert_true(condition, message):
    if not condition:
        raise AssertionError(message)


def assert_close(actual, expected, message, atol=1e-6):
    diff = float((actual - expected).abs().max().item()) if actual.numel() else 0.0
    assert_true(diff <= atol, "{} (max diff {:.3e})".format(message, diff))


def test_single_handle_modes_identical():
    mask = make_mask(region=(4, 12, 2, 14))
    handles = [[8.0, 8.0]]
    targets = [[11.0, 8.0]]
    flows = {mode: compute(mode, mask, handles, targets)[0] for mode in PARTITION_MODES}
    assert_close(flows["full_mask_hard"], flows["absolute"], "single: hard == absolute")
    assert_close(flows["fusion"], flows["absolute"], "single: fusion == absolute")
    flow = flows["absolute"]
    assert_true(torch.isfinite(flow).all().item(), "single: flow finite")
    assert_true(
        float(flow[mask[0, 0] == 0].abs().max().item()) == 0.0,
        "single: flow outside mask is zero",
    )
    assert_close(
        flow[8, 8],
        torch.tensor([3.0, 0.0]),
        "single: exact anchor displacement",
        atol=1e-5,
    )
    outside = torch.zeros_like(flow)
    outside[mask[0, 0] > 0] = flow[mask[0, 0] > 0]
    assert_close(outside, flow, "single: no leakage outside mask")


def test_opposing_handles_nearest_equals_absolute():
    mask = make_mask()
    handles = [[6.0, 8.0], [10.0, 8.0]]
    targets = [[2.0, 8.0], [14.0, 8.0]]
    abs_flow, abs_diag = compute("absolute", mask, handles, targets)
    hard_flow, hard_diag = compute("full_mask_hard", mask, handles, targets)
    assert_close(hard_flow, abs_flow, "opposing: hard reproduces absolute", atol=1e-7)
    assert_true(torch.isfinite(hard_flow).all().item(), "opposing: hard finite")
    assert_true(torch.isfinite(abs_flow).all().item(), "opposing: absolute finite")
    assert_true(abs_diag["handle_residual_in_mask"] == [True, True], "opposing: anchors in mask")
    for residual in hard_diag["handle_residuals"]:
        assert_true(
            residual is not None and np.hypot(*residual) < 1e-5,
            "opposing: exact anchor residual for hard control",
        )


def test_fusion_inverse_square_weights_and_anchors():
    mask = make_mask()
    handles = [[6.0, 8.0], [10.0, 8.0]]
    targets = [[2.0, 8.0], [14.0, 8.0]]
    flow, diag = compute("fusion", mask, handles, targets)
    weights = diag["weights"]
    assert_true(torch.isfinite(flow).all().item(), "fusion: flow finite")
    assert_true(
        abs(diag["weights_sum_min"] - 1.0) < 1e-6
        and abs(diag["weights_sum_max"] - 1.0) < 1e-6,
        "fusion: weights sum to 1 on the mask",
    )

    # Exact anchors are one-hot, so the flow is the full handle displacement.
    for i, (x, y) in enumerate([(6, 8), (10, 8)]):
        assert_true(
            abs(float(weights[i, y, x].item()) - 1.0) < 1e-6,
            "fusion: anchor {} is one-hot".format(i),
        )
        expected = torch.tensor(targets[i]) - torch.tensor(handles[i])
        assert_close(flow[y, x], expected, "fusion: anchor {} exact".format(i), atol=1e-5)

    # Away from anchors the weights are genuinely inverse-square: at (8, 8)
    # both distances are 2, so both weights are 1/(4+eps) normalized = 0.5.
    assert_true(
        abs(float(weights[0, 8, 8].item()) - 0.5) < 1e-5
        and abs(float(weights[1, 8, 8].item()) - 0.5) < 1e-5,
        "fusion: inverse-square weights at the midpoint",
    )
    assert_true(diag["cancellation_pixels"] >= 0, "fusion: cancellation counter present")


def test_duplicate_points_and_conflicting_targets():
    mask = make_mask()
    handles = [[8.0, 8.0], [8.0, 8.0]]
    targets = [[8.0, 4.0], [8.0, 12.0]]
    abs_flow, abs_diag = compute("absolute", mask, handles, targets)
    hard_flow, _ = compute("full_mask_hard", mask, handles, targets)
    fusion_flow, fusion_diag = compute("fusion", mask, handles, targets)

    assert_true(torch.isfinite(abs_flow).all().item(), "duplicate: absolute finite")
    assert_true(torch.isfinite(hard_flow).all().item(), "duplicate: hard finite")
    assert_true(torch.isfinite(fusion_flow).all().item(), "duplicate: fusion finite")
    assert_true(
        abs_diag["per_handle_assigned_pixels"][1] == 0,
        "duplicate: second Voronoi cell is empty and handled",
    )
    assert_close(hard_flow, abs_flow, "duplicate: hard == absolute", atol=1e-7)
    assert_close(
        abs_flow[8, 8],
        torch.tensor([0.0, -4.0]),
        "duplicate: earliest input keeps the anchor in absolute mode",
        atol=1e-5,
    )

    # Exact ties at the coincident anchor keep the earliest input order.
    assert_true(
        abs(float(fusion_diag["weights"][0, 8, 8].item()) - 1.0) < 1e-6
        and abs(float(fusion_diag["weights"][1, 8, 8].item())) < 1e-6,
        "duplicate: fusion anchor tie keeps earliest handle",
    )


def test_degenerate_mask_and_constant_depth():
    mask = torch.zeros(1, 1, 16, 16)
    mask[0, 0, 8, 8] = 1.0
    handles = [[8.0, 8.0]]
    targets = [[10.0, 8.0]]
    for depth_mode in ("ramp", "constant"):
        anchor_flows = []
        for mode in PARTITION_MODES:
            flow, diag = compute(mode, mask, handles, targets, depth_mode=depth_mode)
            assert_true(
                torch.isfinite(flow).all().item(),
                "degenerate: {} / {} finite".format(depth_mode, mode),
            )
            # The baseline R carries PairwiseDistance's 1e-6 epsilon even for
            # a single pixel, so the baseline field weight is not exactly 1.
            # We preserve that formula; the anchor must still point +x and be
            # identical across modes (N == 1 uses one shared path).
            anchor = flow[8, 8]
            assert_true(float(anchor[0].item()) > 0.0, "degenerate: anchor moves +x")
            assert_close(
                anchor[1],
                torch.tensor(0.0),
                "degenerate: anchor has no y component",
                atol=1e-6,
            )
            anchor_flows.append(anchor)
            assert_true(diag["mask_pixels"] == 1, "degenerate: one mask pixel")
        assert_close(
            anchor_flows[1], anchor_flows[0], "degenerate: hard == absolute", atol=1e-7
        )
        assert_close(
            anchor_flows[2], anchor_flows[0], "degenerate: fusion == absolute", atol=1e-7
        )


def test_empty_mask():
    mask = torch.zeros(1, 1, 16, 16)
    handles = [[8.0, 8.0]]
    targets = [[10.0, 8.0]]
    for mode in PARTITION_MODES:
        flow, diag = compute(mode, mask, handles, targets)
        assert_true(float(flow.abs().max().item()) == 0.0, "empty: zero flow " + mode)
        assert_true(diag["mask_pixels"] == 0, "empty: mask pixel count " + mode)


def test_baseline_equivalence():
    """Load the initial-release function and compare the absolute path."""
    source = subprocess.check_output(
        ["git", "show", "7983ba0:utils/drag_utils.py"], cwd=ROOT
    ).decode("utf-8")
    temp_dir = tempfile.mkdtemp(prefix="geodrag_baseline_")
    baseline_path = os.path.join(temp_dir, "baseline_drag_utils.py")
    with open(baseline_path, "w") as handle:
        handle.write(source)

    spec = importlib.util.spec_from_file_location(
        "baseline_drag_utils", baseline_path
    )
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)

    mask = make_mask(region=(3, 13, 2, 14))
    handles = torch.tensor([[5.0, 7.0], [11.0, 9.0]])
    targets = torch.tensor([[3.0, 5.0], [13.0, 12.0]])
    source_image = make_source()

    expected = baseline.displacement_field_computation(
        FakeDepth("ramp"),
        source_image,
        mask,
        handles,
        targets,
        gamma_ratio=1.0,
        upper_scale=5.0,
        lower_scale=0.0,
        alpha=1.0,
        beta=1.0,
        scale=1.0,
    )
    actual = displacement_field_computation(
        FakeDepth("ramp"),
        source_image,
        mask,
        handles,
        targets,
        gamma_ratio=1.0,
        upper_scale=5.0,
        lower_scale=0.0,
        alpha=1.0,
        beta=1.0,
        scale=1.0,
        partition_mode="absolute",
    )
    assert_close(actual, expected, "baseline: absolute path unchanged", atol=1e-7)


def test_preview_common_scale():
    mask = make_mask()
    small, _ = compute(
        "fusion", mask, [[6.0, 8.0]], [[6.5, 8.0]]
    )
    large, _ = compute(
        "fusion", mask, [[6.0, 8.0]], [[10.0, 8.0]]
    )
    assert_true(
        float(flow_magnitudes(large).max()) > float(flow_magnitudes(small).max()),
        "preview: test flows have different magnitudes",
    )
    common = float(flow_magnitudes(large).max())
    p_small = render_flow_preview(small, max_magnitude=common, target_hw=(128, 128), label="small")
    p_large = render_flow_preview(large, max_magnitude=common, target_hw=(128, 128), label="large")
    assert_true(p_small.shape == p_large.shape, "preview: common-size panels")
    mosaic = render_horizontal_mosaic([p_small, p_large])
    assert_true(mosaic.ndim == 3 and mosaic.shape[-1] == 3, "preview: RGB mosaic")
    image = make_source()
    panel = render_image_panel(image, label="source")
    assert_true(panel.shape[0] == image.shape[0] + 30, "preview: image header")


def test_compare_interface_pipeline():
    """Exercise the real UI callback (saving, mosaics, JSON, status) on CPU."""
    import tempfile

    from utils import ui_utils

    class FakeDragModel:
        vae_scale_factor = 8

    height = width = 128
    source = make_source(height, width)
    mask = np.zeros((height, width), dtype=np.float32)
    mask[32:96, 32:96] = 1.0
    points = [[40, 64], [88, 64]]
    latent_h = latent_w = height // 8

    flows = {}
    diagnostics = {}
    images = {}
    for idx, mode in enumerate(PARTITION_MODES):
        flow = torch.zeros(latent_h, latent_w, 2)
        flow[2:14, 2:14, 0] = 1.0 + idx
        flows[mode] = flow
        diagnostics[mode] = {
            "mode": mode,
            "weights": torch.ones(2, latent_h, latent_w) / 2.0,
            "handle_residuals": [[0.0, 0.0], [0.0, 0.0]],
            "handle_residual_in_mask": [True, True],
            "per_handle_R": [2.0, 2.0],
            "per_handle_gamma": [4.0, 4.0],
            "per_handle_active": [True, True],
            "per_handle_assigned_pixels": [50, 50],
            "weights_sum_min": 1.0,
            "weights_sum_max": 1.0,
            "zero_field_pixels": 0,
            "cancellation_pixels": 0,
            "mask_pixels": 100,
            "inactive_handles": [],
        }
        images[mode] = torch.zeros(1, 3, height, width)

    def fake_run_drag_compare(drag_model, depth_model, model_input, configs,
                              lora_path, **kwargs):
        assert model_input["handle_points"].shape == (1, 2)
        assert model_input["target_points"].shape == (1, 2)
        return {
            "modes": list(PARTITION_MODES),
            "flows": flows,
            "diagnostics": diagnostics,
            "images": images,
            "updated_codes": {},
            "interpolation_masks": {},
            "depth_map": None,
            "seed": 0,
        }

    original = ui_utils.run_drag_compare
    ui_utils.run_drag_compare = fake_run_drag_compare
    temp_dir = tempfile.mkdtemp(prefix="geodrag_ui_")
    try:
        final_mosaic, flow_mosaic, status = ui_utils.run_compare_interface(
            {"drag_model": FakeDragModel(), "depth_predictor": object()},
            source,
            source,
            mask,
            "",
            points,
            "runwayml/stable-diffusion-v1-5",
            "SimianLuo/LCM_Dreamshaper_v7",
            "default",
            "vitl",
            0.7,
            10,
            1.0,
            5,
            0,
            1.0,
            1.0,
            0.0,
            1.0,
            1.0,
            1.0,
            "interpolation",
            "static",
            "first-win",
            None,
            "cpu",
            save_dir=temp_dir,
            dtype=torch.float16,
        )
    finally:
        ui_utils.run_drag_compare = original

    assert_true(final_mosaic.ndim == 3, "ui: final mosaic is an image")
    assert_true(flow_mosaic.ndim == 3, "ui: flow mosaic is an image")
    assert_true("Compare complete" in status, "ui: status populated")
    out_dir = os.path.join(temp_dir, "compare")
    for name in (
        "compare_final.png",
        "compare_flow.png",
        "compare_diagnostics.json",
        "flow_absolute.npy",
        "flow_full_mask_hard.npy",
        "flow_fusion.npy",
    ):
        assert_true(os.path.exists(os.path.join(out_dir, name)), "ui: saved " + name)

    # Input validation must fail clearly instead of reaching torch.
    for bad_mask, bad_points, needle in (
        (np.zeros((height, width), dtype=np.float32), points, "empty"),
        (mask, [[40, 64]], "pair"),
        (mask, [[40, 64], [88, 64], [60, 60]], "odd"),
    ):
        try:
            ui_utils.run_compare_interface(
                {"drag_model": FakeDragModel(), "depth_predictor": object()},
                source, source, bad_mask, "", bad_points,
                "runwayml/stable-diffusion-v1-5",
                "SimianLuo/LCM_Dreamshaper_v7", "default", "vitl",
                0.7, 10, 1.0, 5, 0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0,
                "interpolation", "static", "first-win", None, "cpu",
                save_dir=temp_dir, dtype=torch.float16,
            )
            raise AssertionError("ui: invalid input was accepted")
        except ValueError as exc:
            assert_true(needle in str(exc).lower(), "ui: clear validation message")


def test_app_callback():
    import gradio as gr

    original_launch = gr.Blocks.launch
    gr.Blocks.launch = lambda *args, **kwargs: None
    try:
        import app as app_module
    finally:
        gr.Blocks.launch = original_launch

    called = {}

    def fake_compare(models_obj, *rest):
        called["models"] = models_obj
        called["n_args"] = len(rest)
        return (
            np.zeros((8, 24, 3), dtype=np.uint8),
            np.zeros((8, 24, 3), dtype=np.uint8),
            "fake status",
        )

    original_fn = app_module.run_compare_interface
    app_module.run_compare_interface = fake_compare
    try:
        outputs = app_module.compare_guard(object(), *([1] * 25))
    finally:
        app_module.run_compare_interface = original_fn

    assert_true(called.get("n_args") == 25, "app: callback forwards all inputs")
    assert_true(len(outputs) == 4, "app: callback returns images, status, accordion")
    assert_true(outputs[2] == "fake status", "app: status forwarded")
    assert_true(isinstance(outputs[3], dict), "app: accordion update returned")

    try:
        app_module.compare_guard(None)
        raise AssertionError("app: guard should reject missing models")
    except gr.Error:
        pass

    # The Compare button must actually be registered on the demo. Gradio
    # 3.41 stores dependencies as a list; newer versions may use a dict.
    registered = getattr(app_module.demo, "fns", [])
    if hasattr(registered, "values"):
        registered = registered.values()
    found = any(
        getattr(block_fn, "fn", None) is app_module.compare_guard
        for block_fn in registered
    )
    assert_true(found, "app: compare_guard is wired into the Gradio demo")


def gpu_smoke():
    from utils.prepare_utils import prepare_models
    from utils.drag_utils import run_drag_compare
    from utils.prepare_utils import postprocess_output

    device = torch.device("cuda")
    dtype = torch.float16
    models = prepare_models(
        base_model="runwayml/stable-diffusion-v1-5",
        unet="SimianLuo/LCM_Dreamshaper_v7",
        vae="default",
        DepthPredictor={
            "encoder": "vitl",
            "pretrained": "checkpoints/depth_anything_v2_vitl.pth",
        },
        device=device,
        dtype=dtype,
    )

    height = width = 512
    image = make_source(height, width)
    latent_h = latent_w = height // 8
    mask = torch.zeros(1, 1, latent_h, latent_w, dtype=torch.float32)
    mask[:, :, 20:44, 20:44] = 1.0
    handle_points = torch.tensor([[26.0, 32.0], [38.0, 32.0]], dtype=torch.float32)
    target_points = torch.tensor([[18.0, 32.0], [46.0, 32.0]], dtype=torch.float32)
    original_t = torch.from_numpy(image).float() / 127.5 - 1.0
    original_t = original_t.permute(2, 0, 1).unsqueeze(0)

    configs = {
        "guidance_scale": 1.0,
        "n_inference_step": 4,
        "n_actual_inference_step": 4,
        "gamma": 1.0,
        "upper_scale": 5.0,
        "lower_scale": 0.0,
        "alpha": 1.0,
        "beta": 1.0,
        "tau": 1.0,
        "eta": 0.0,
        "points_scale": 1.0,
        "fill_mode": "interpolation",
        "interpolation_model": "static",
        "relocation_model": "first-win",
        "fusion_eps": 1e-6,
    }
    model_input = {
        "original_image": original_t.to(device, dtype),
        "prompt": "",
        "mask": mask.to(device),
        "handle_points": handle_points.to(device, dtype),
        "target_points": target_points.to(device, dtype),
        "image": image,
    }
    result = run_drag_compare(
        models["drag_model"],
        models["depth_predictor"],
        model_input,
        configs,
        lora_path=None,
        modes=PARTITION_MODES,
        seed=0,
        device=device,
        dtype=dtype,
    )

    out_dir = os.path.join(ROOT, "app_results", "compare_gpu_smoke")
    os.makedirs(out_dir, exist_ok=True)
    final_panels = []
    flow_panels = []
    common = max(
        float(flow_magnitudes(result["flows"][mode]).max())
        for mode in PARTITION_MODES
    )
    from utils.drag_utils import render_flow_preview, render_image_panel

    for mode in PARTITION_MODES:
        final = postprocess_output(result["images"][mode], height, width)
        assert_true(np.isfinite(final).all(), "gpu: final finite " + mode)
        final_panels.append(render_image_panel(final, label=mode))
        flow_panels.append(
            render_flow_preview(
                result["flows"][mode],
                max_magnitude=common,
                target_hw=(height, width),
                label=mode,
            )
        )
    Image.fromarray(render_horizontal_mosaic(final_panels)).save(
        os.path.join(out_dir, "compare_final.png")
    )
    Image.fromarray(render_horizontal_mosaic(flow_panels)).save(
        os.path.join(out_dir, "compare_flow.png")
    )
    print("GPU smoke OK; outputs in", out_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-smoke", action="store_true")
    args = parser.parse_args()

    tests = [
        test_baseline_equivalence,
        test_single_handle_modes_identical,
        test_opposing_handles_nearest_equals_absolute,
        test_fusion_inverse_square_weights_and_anchors,
        test_duplicate_points_and_conflicting_targets,
        test_degenerate_mask_and_constant_depth,
        test_empty_mask,
        test_preview_common_scale,
        test_compare_interface_pipeline,
        test_app_callback,
    ]
    failures = []
    for test in tests:
        try:
            test()
            print("PASS", test.__name__)
        except Exception:
            failures.append(test.__name__)
            print("FAIL", test.__name__)
            traceback.print_exc()

    if args.gpu_smoke:
        try:
            gpu_smoke()
            print("PASS gpu_smoke")
        except Exception:
            failures.append("gpu_smoke")
            print("FAIL gpu_smoke")
            traceback.print_exc()

    if failures:
        print("FAILED:", ", ".join(failures))
        return 1
    print("ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
