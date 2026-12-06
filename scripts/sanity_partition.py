"""Synthetic sanity checks for the partition / fusion modes.

Run from the repository root:

    python scripts/sanity_partition.py

The script deliberately avoids the diffusion model and the real depth network:
it uses a tiny toy depth predictor on a 32x32 latent grid, so it runs on CPU in
a couple of seconds.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.drag_utils import displacement_field_computation  # noqa: E402


H = W = 32
# Inclusive bounds 4..28 give a 25x25 mask whose enclosing-circle center is
# (16, 16); this keeps the synthetic symmetry checks exact.
MASK_TOP, MASK_LEFT, MASK_BOTTOM, MASK_RIGHT = 4, 4, 29, 29


class ToyDepth:
    """Minimal stand-in for DepthAnythingV2.infer_image."""

    def __init__(self, depth):
        self.depth = np.asarray(depth, dtype=np.float32)

    def infer_image(self, image_bgr):
        return self.depth.copy()


def make_mask():
    mask = torch.zeros(1, 1, H, W, dtype=torch.bool)
    mask[..., MASK_TOP:MASK_BOTTOM, MASK_LEFT:MASK_RIGHT] = True
    return mask


def make_image():
    image = np.zeros((H, W, 3), dtype=np.uint8)
    image[..., 0] = 96
    image[..., 1] = 160
    image[..., 2] = 200
    return image


def constant_depth(value=0.5):
    return np.full((H, W), value, dtype=np.float32)


def gradient_depth():
    row = np.linspace(0.0, 1.0, W, dtype=np.float32)
    return np.tile(row, (H, 1))


def split_depth():
    depth = np.full((H, W), 0.2, dtype=np.float32)
    depth[:, W // 2:] = 0.8
    return depth


def run_mode(mode, handles, targets, depth, diagnose=True, **kwargs):
    handles = torch.tensor(handles, dtype=torch.float32)
    targets = torch.tensor(targets, dtype=torch.float32)
    return displacement_field_computation(
        ToyDepth(depth),
        make_image(),
        make_mask(),
        handles,
        targets,
        gamma_ratio=1.0,
        upper_scale=5.0,
        lower_scale=0.0,
        alpha=1.0,
        beta=1.0,
        scale=1.0,
        partition_mode=mode,
        return_diagnostics=diagnose,
        **kwargs,
    )


def assert_close(actual, expected, name, atol=1e-5):
    if not torch.allclose(actual, expected, atol=atol, rtol=0.0):
        diff = (actual - expected).abs().max().item()
        raise AssertionError(f"{name}: max abs diff {diff:.3e} > {atol:.1e}")


def test_single_handle_modes_match():
    depth = gradient_depth()
    handles = [[16.0, 16.0]]
    targets = [[24.0, 16.0]]
    flow_abs, _ = run_mode("absolute", handles, targets, depth, depth_weight=0.0)
    flow_hard, _ = run_mode("full_mask_hard", handles, targets, depth)
    flow_fuse, _ = run_mode("fusion", handles, targets, depth)
    assert_close(flow_hard, flow_abs, "single-handle full_mask_hard")
    assert_close(flow_fuse, flow_abs, "single-handle fusion")
    print("PASS test_single_handle_modes_match")


def test_mask_outside_is_zero_and_finite():
    depth = gradient_depth()
    handles = [[10.0, 10.0], [22.0, 22.0]]
    targets = [[16.0, 10.0], [16.0, 22.0]]
    mask = make_mask()[0, 0]
    for mode in ("absolute", "full_mask_hard", "fusion"):
        flow, diag = run_mode(mode, handles, targets, depth)
        if not torch.isfinite(flow).all():
            raise AssertionError(f"{mode}: flow contains NaN/Inf")
        if flow[~mask].abs().max().item() != 0.0:
            raise AssertionError(f"{mode}: flow outside mask is non-zero")
        weights = diag["weights"]
        if weights is not None and weights[..., ~mask].abs().max().item() != 0.0:
            raise AssertionError(f"{mode}: weights outside mask are non-zero")
    print("PASS test_mask_outside_is_zero_and_finite")


def test_fusion_weights_sum_to_one():
    depth = gradient_depth()
    handles = [[10.0, 10.0], [22.0, 22.0], [16.0, 26.0]]
    targets = [[16.0, 10.0], [16.0, 22.0], [16.0, 20.0]]
    _, diag = run_mode("fusion", handles, targets, depth)
    weights = diag["weights"]
    sums = weights.sum(dim=0)
    mask = make_mask()[0, 0]
    assert_close(sums[mask], torch.ones_like(sums[mask]), "weight sums inside mask")
    if sums[~mask].abs().max().item() != 0.0:
        raise AssertionError("fusion weights outside mask should be zero")
    print("PASS test_fusion_weights_sum_to_one")


def test_depth_lambda_zero_matches_spatial_fusion():
    depth = split_depth()
    handles = [[8.0, 16.0], [24.0, 16.0]]
    targets = [[8.0, 10.0], [24.0, 22.0]]
    flow_none, _ = run_mode("fusion", handles, targets, depth, fusion_depth_mode="none")
    flow_zero, _ = run_mode(
        "fusion",
        handles,
        targets,
        depth,
        fusion_depth_mode="similarity",
        fusion_depth_lambda=0.0,
    )
    assert_close(flow_zero, flow_none, "fusion lambda=0")
    print("PASS test_depth_lambda_zero_matches_spatial_fusion")


def test_absolute_depth_zero_matches_euclidean_argmin():
    depth = gradient_depth()
    handles = torch.tensor([[10.0, 10.0], [22.0, 22.0], [12.0, 24.0]])
    targets = torch.tensor([[16.0, 10.0], [16.0, 22.0], [18.0, 20.0]])
    _, diag = run_mode(
        "absolute", handles.tolist(), targets.tolist(), depth, depth_weight=0.0
    )
    mask = make_mask()[0, 0]
    coords = mask.nonzero(as_tuple=False)  # [M, 2] (y, x)
    xy = coords[:, [1, 0]].float()
    dist = torch.norm(xy[:, None, :] - handles[None, :, :], dim=-1)
    assign = dist.argmin(dim=-1)
    expected = torch.zeros(3, H, W)
    expected[assign, coords[:, 0], coords[:, 1]] = 1.0
    assert_close(diag["weights"], expected, "absolute depth_weight=0 weights")
    print("PASS test_absolute_depth_zero_matches_euclidean_argmin")


def test_constant_depth_disables_gate():
    depth = constant_depth(0.5)
    handles = [[10.0, 10.0], [22.0, 22.0]]
    targets = [[16.0, 10.0], [16.0, 22.0]]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        flow_none, _ = run_mode("fusion", handles, targets, depth)
        flow_gate, diag = run_mode(
            "fusion",
            handles,
            targets,
            depth,
            fusion_depth_mode="similarity",
            fusion_depth_lambda=5.0,
        )
    if not diag["depth_term_disabled"]:
        raise AssertionError("constant depth should disable the depth gate")
    if diag["depth_term_disable_reason"] != "degenerate depth range":
        raise AssertionError(f"unexpected reason: {diag['depth_term_disable_reason']}")
    assert_close(flow_gate, flow_none, "constant-depth fusion")
    if not any("depth term disabled" in str(w.message) for w in caught):
        raise AssertionError("expected a warning when the depth gate is disabled")
    print("PASS test_constant_depth_disables_gate")


def test_equidistant_pixel_gets_equal_weights():
    depth = gradient_depth()
    handles = [[12.0, 16.0], [20.0, 16.0]]
    targets = [[12.0, 8.0], [20.0, 24.0]]
    _, diag = run_mode("fusion", handles, targets, depth, fusion_power=2.0)
    weights = diag["weights"][:, 16, 16]
    assert_close(weights, torch.tensor([0.5, 0.5]), "equidistant weights", atol=1e-6)
    print("PASS test_equidistant_pixel_gets_equal_weights")


def test_opposite_fields_cancel_and_are_counted():
    # A constant depth map keeps the geometry-aware influence identical for both
    # handles, so their opposite displacement vectors cancel exactly at x=16.
    depth = constant_depth()
    handles = [[12.0, 16.0], [20.0, 16.0]]
    targets = [[20.0, 16.0], [12.0, 16.0]]
    flow, diag = run_mode("fusion", handles, targets, depth, fusion_power=2.0)
    if flow[16, 16].norm().item() > 1e-5:
        raise AssertionError(
            f"opposite fields should cancel at the midpoint, got {flow[16, 16]}"
        )
    if diag["cancellation_pixels"] <= 0:
        raise AssertionError("expected cancellation pixels to be counted")
    print("PASS test_opposite_fields_cancel_and_are_counted")


def test_anchor_one_hot_and_overlap_diagnostics():
    depth = gradient_depth()
    handles = [[14.0, 16.0], [18.0, 16.0]]
    targets = [[14.0, 8.0], [18.0, 24.0]]
    _, diag = run_mode(
        "fusion",
        handles,
        targets,
        depth,
        fusion_anchor_radius=3.0,
    )
    weights = diag["weights"]
    if weights[1, 16, 16].item() != 0.0 or weights[0, 16, 16].item() != 1.0:
        raise AssertionError(
            "equidistant anchor should pick the earliest handle, got "
            f"{weights[:, 16, 16]}"
        )
    if diag["anchor_overlap_pixels"] <= 0:
        raise AssertionError("expected anchor overlap pixels")
    if diag["anchor_conflicting_target_pixels"] <= 0:
        raise AssertionError("expected conflicting-target anchor pixels")
    print("PASS test_anchor_one_hot_and_overlap_diagnostics")


def test_full_mask_hard_and_fusion_share_fields():
    depth = gradient_depth()
    handles = [[10.0, 10.0], [22.0, 22.0]]
    targets = [[16.0, 10.0], [16.0, 22.0]]
    flow_fuse, diag_fuse = run_mode("fusion", handles, targets, depth)
    flow_hard, diag_hard = run_mode("full_mask_hard", handles, targets, depth)
    fields = diag_fuse["fields"]
    assert_close(diag_hard["fields"], fields, "shared fields")
    expected_fuse = (diag_fuse["weights"].unsqueeze(-1) * fields).sum(dim=0)
    expected_hard = (diag_hard["weights"].unsqueeze(-1) * fields).sum(dim=0)
    assert_close(flow_fuse, expected_fuse, "fusion reconstruction")
    assert_close(flow_hard, expected_hard, "full_mask_hard reconstruction")
    print("PASS test_full_mask_hard_and_fusion_share_fields")


def test_depth_gate_suppresses_other_side():
    depth = split_depth()
    handles = [[8.0, 16.0], [24.0, 16.0]]
    targets = [[8.0, 10.0], [24.0, 22.0]]
    _, diag_spatial = run_mode("fusion", handles, targets, depth)
    _, diag_depth = run_mode(
        "fusion",
        handles,
        targets,
        depth,
        fusion_depth_mode="similarity",
        fusion_depth_lambda=10.0,
    )
    left = 12
    y = 16
    spatial = diag_spatial["weights"][:, y, left]
    gated = diag_depth["weights"][:, y, left]
    if not gated[0] > spatial[0]:
        raise AssertionError(f"depth gate should raise left weight: {spatial} -> {gated}")
    if not gated[1] < spatial[1]:
        raise AssertionError(f"depth gate should lower right weight: {spatial} -> {gated}")
    print("PASS test_depth_gate_suppresses_other_side")


def test_coincident_conflicting_handles_are_recorded():
    depth = gradient_depth()
    handles = [[16.0, 16.0], [16.0, 16.0]]
    targets = [[20.0, 16.0], [12.0, 16.0]]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, diag = run_mode("fusion", handles, targets, depth)
    if diag["coincident_conflicting_handles"] != [[0, 1]]:
        raise AssertionError(
            f"unexpected coincident conflicts: {diag['coincident_conflicting_handles']}"
        )
    if not any("coincident handles" in str(w.message) for w in caught):
        raise AssertionError("expected a warning for coincident conflicting handles")
    print("PASS test_coincident_conflicting_handles_are_recorded")


def test_default_depth_weight_is_four():
    """Old configs without the key must keep the previous depth_weight=4 path."""
    depth = gradient_depth()
    handles = [[10.0, 10.0], [22.0, 22.0]]
    targets = [[16.0, 10.0], [16.0, 22.0]]
    flow_default, _ = run_mode("absolute", handles, targets, depth)
    flow_dw4, _ = run_mode("absolute", handles, targets, depth, depth_weight=4.0)
    assert_close(flow_default, flow_dw4, "default depth_weight=4")
    print("PASS test_default_depth_weight_is_four")


def test_validation_errors():
    depth = gradient_depth()
    handles = [[16.0, 16.0]]
    targets = [[24.0, 16.0]]

    def expect_value_error(**kwargs):
        try:
            run_mode("fusion", handles, targets, depth, **kwargs)
        except ValueError:
            return
        raise AssertionError(f"expected ValueError for {kwargs}")

    try:
        run_mode("bogus", handles, targets, depth)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for an unknown partition mode")

    expect_value_error(fusion_power=-1.0)
    expect_value_error(fusion_eps=0.0)
    expect_value_error(fusion_depth_mode="bogus")
    expect_value_error(fusion_depth_lambda=-1.0)
    expect_value_error(fusion_depth_norm="bogus")

    try:
        run_mode("fusion", [[99.0, 16.0]], targets, depth)
    except ValueError as exc:
        if "latent grid" not in str(exc):
            raise AssertionError(f"unexpected error message: {exc}")
    else:
        raise AssertionError("out-of-bounds handle should raise ValueError")
    print("PASS test_validation_errors")


def main():
    tests = [
        test_single_handle_modes_match,
        test_mask_outside_is_zero_and_finite,
        test_fusion_weights_sum_to_one,
        test_depth_lambda_zero_matches_spatial_fusion,
        test_absolute_depth_zero_matches_euclidean_argmin,
        test_constant_depth_disables_gate,
        test_equidistant_pixel_gets_equal_weights,
        test_opposite_fields_cancel_and_are_counted,
        test_anchor_one_hot_and_overlap_diagnostics,
        test_full_mask_hard_and_fusion_share_fields,
        test_depth_gate_suppresses_other_side,
        test_coincident_conflicting_handles_are_recorded,
        test_default_depth_weight_is_four,
        test_validation_errors,
    ]
    failures = 0
    for test in tests:
        try:
            test()
        except Exception as exc:  # noqa: BLE001 - report every failed check
            failures += 1
            print(f"FAIL {test.__name__}: {exc}")
    if failures:
        print(f"\n{failures} sanity check(s) failed")
        return 1
    print(f"\nAll {len(tests)} sanity checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
