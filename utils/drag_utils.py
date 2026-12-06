from math import tau
import copy
import math
import warnings

import cv2
import numpy as np
import torch
import torch.nn.functional as F

# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = #
# = = = = = = = Displacement Field Computation = = = = = = = = #
# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = #

pdist = torch.nn.PairwiseDistance(p=2)

def get_rectangle(mask: torch.Tensor):
    """Compute the bounding rectangle of the nonzero (True) region in a binary mask.
    
    Args:
        mask (Bool[Tensor, 'H W']): 
            A binary mask tensor where nonzero (True) elements represent the region of interest. 
            The tensor is expected to be 2D, with shape (height, width).

    Returns:
        rect (Float[Tensor, '4 2']): 
            A tensor containing the coordinates of the four corners of the bounding rectangle.
            The corners are ordered as [top-left, top-right, bottom-left, bottom-right].
        left_top (Float[Tensor, '2']): Coordinates of the top-left corner (y, x).
        left_bottom (Float[Tensor, '2']): Coordinates of the bottom-left corner (y, x).
        right_top (Float[Tensor, '2']): Coordinates of the top-right corner (y, x).
        right_bottom (Float[Tensor, '2']): Coordinates of the bottom-right corner (y, x).
    """
    index_1 = torch.nonzero(mask)   
    min_y,min_x = torch.min(index_1,dim=0)[0][-2:]
    max_y,max_x = torch.max(index_1,dim=0)[0][-2:]
    left_top = torch.Tensor((min_y, min_x)).to(device=mask.device)
    left_bottom = torch.Tensor((min_y, max_x)).to(device=mask.device)
    right_top = torch.Tensor((max_y, min_x)).to(device=mask.device)
    right_bottom = torch.Tensor((max_y, max_x)).to(device=mask.device)
    rect = torch.stack((left_top, left_bottom, right_top, right_bottom),dim=0).to(device=mask.device)
    return rect, left_top, left_bottom, right_top, right_bottom

def get_circle(mask: torch.Tensor):
    """Compute the center and radius of the minimum enclosing circle for a binary mask.
    
    Args:
        mask (Bool[Tensor, '1 1 H W']): 
            A binary mask tensor where nonzero (True) elements represent the region of interest. 
            The tensor is expected to be 4D with shape (1, 1, height, width).
            
    Returns:
        center (Float[Tensor, '2']): Coordinates of the circle center (y, x).
        radius (float): Radius of the circle.
    
    """
    rect, left_top, left_bottom, right_top, right_bottom = get_rectangle(mask=mask)
    center = torch.Tensor(((left_top[0] + right_bottom[0]) / 2, (left_top[1] + right_bottom[1]) / 2)).to(device=mask.device)  # y,x
    radius = pdist(center, left_top) 
    return center,radius

"""
NOTE: The following two functions (estimate_beta_from_depth and estimate_alpha_from_depth) are
empirical designs to adaptively adjust the parameters based on depth statistics. However, they are not
strictly necessary for the method to work, and we do not use them in all experiments.
"""
def estimate_alpha_from_depth(depth, mask, beta=4, center_contrast=1.0, min_alpha=0.5, max_alpha=1.2):
    masked_depth = depth[mask.bool()]
    if masked_depth.numel() == 0:
        return 1.0  # fallback
    depth_std = torch.std(masked_depth)
    depth_mean = torch.mean(masked_depth)
    contrast = depth_std / (depth_mean + 1e-6)  # depth variation ratio
    # Normalize contrast to [0, 1]
    norm_c = torch.sigmoid(beta * (contrast - center_contrast))  # adjust 4.0 or center as needed
    alpha = min_alpha + (max_alpha - min_alpha) * norm_c

    return alpha.item()

def estimate_beta_from_depth(depth: torch.Tensor,
                              mask: torch.Tensor,
                              center_contrast=0.08,
                              slope=3.5,
                              min_beta=1.0,
                              max_beta=1.7) -> float:
    masked_depth = depth[mask.bool()]
    if masked_depth.numel() == 0:
        return 1.8  # fallback

    std = torch.std(masked_depth)
    mean = torch.mean(masked_depth)
    contrast = std / (mean + 1e-6)
    norm_c = torch.sigmoid(-slope * (contrast - center_contrast))
    beta = min_beta + (max_beta - min_beta) * norm_c
    return beta.item()

# Influence functions
def plane_aware_influence_fun(
    handle, 
    mask, 
    H, W, O, R, 
    beta, 
    device, 
    mode='linear', # FIXME: 'linear'
    depth=None
):
    O = O.flip(0)
    index_1 = torch.nonzero(mask, as_tuple=False)  # [N, 2]
    grid = index_1[:, [1, 0]].float()  

    # Calculate the maximum distance from the handle to the mask boundary
    delta = grid - handle[None, None, :]
    delta_norm = delta.norm(dim=-1) + 1e-6
    OA = O - handle # [2]
    OA_norm = OA.norm(dim=-1) + 1e-6
    cos_theta = (delta @ OA) / (delta_norm * OA_norm)
    sign_map = torch.where(cos_theta > 0, torch.tensor(1.0, device=device), torch.tensor(-1.0, device=device))  # [H, W]
    L = R + sign_map * OA_norm # [H, W]
    L = torch.clamp(L, min=R)

    if mode == 'auto': # NOTE: Do not use 'auto' mode in all experiments, as it may lead to unstable results.
        beta = estimate_beta_from_depth(depth, mask, center_contrast=0.5, slope=beta, min_beta=1.15, max_beta=1.8)
        print(f"Automatically estimated beta: {beta}")

    # Compute the influence weight (exact baseline expression).
    weight = 1 - (delta_norm / L) ** beta

    weight_full = torch.zeros((H, W), device=device)
    weight_full[index_1[:, 0], index_1[:, 1]] = weight
    return weight_full

# Geometry-aware influence function
def geometry_aware_influence_fun(
    depth, 
    mask, 
    handle, 
    upper_scale=5.0, 
    lower_scale=0.1, 
    mode='linear',  # FIXME: 'linear'
    alpha=1.0
):
    x, y = handle.long()
    # Clamp only for indexing safety; in-grid handles are unchanged.
    x = int(x.clamp(0, depth.shape[1] - 1))
    y = int(y.clamp(0, depth.shape[0] - 1))
    d_h = depth[y, x].clamp(min=1e-4)
    if mode == 'auto': # NOTE: Do not use 'auto' mode in all experiments, as it may lead to unstable results.
        alpha = estimate_alpha_from_depth(depth, mask, beta=alpha)
        print(f"Automatically estimated alpha: {alpha}")
    f = (depth / d_h) ** alpha
    f = torch.clamp(f, min=lower_scale, max=upper_scale)
    f[mask == 0] = 0.0
    return f

# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = #
# = = = = = = = = = = Multi-handle compare helpers = = = = = = = #
# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = #

# Aggregation modes exposed by the Compare button. "absolute" is the
# original GeoDrag behavior and remains the default everywhere.
PARTITION_MODES = ("absolute", "full_mask_hard", "fusion")
PARTITION_MODE_LABELS = {
    "absolute": "Original partition",
    "full_mask_hard": "Full-mask nearest control",
    "fusion": "Full-mask inverse-square",
}

# Coordinates closer than this (in latent cells) are treated as an exact
# anchor and receive a one-hot weight. This is intentionally tiny: it only
# fires when the clicked integer coordinate lands exactly on the pixel grid.
_ANCHOR_TOL = 1e-6


def _validate_partition_mode(partition_mode):
    if partition_mode not in PARTITION_MODES:
        raise ValueError(
            f"partition_mode must be one of {PARTITION_MODES}, got {partition_mode!r}"
        )


def _as_2d_bool_mask(mask):
    """Return a 2-D bool mask and reject non-finite / empty inputs."""
    if not torch.is_tensor(mask):
        mask = torch.as_tensor(mask)
    if mask.is_floating_point() and not torch.isfinite(mask).all().item():
        raise ValueError("mask contains non-finite values")
    if mask.dim() == 4:
        if mask.shape[0] != 1 or mask.shape[1] != 1:
            raise ValueError(
                f"mask must have shape [1, 1, H, W], got {tuple(mask.shape)}"
            )
        mask_2d = mask[0, 0]
    elif mask.dim() == 3:
        mask_2d = mask[0]
    elif mask.dim() == 2:
        mask_2d = mask
    else:
        raise ValueError(
            f"mask must be 2-D, 3-D or 4-D, got {mask.dim()} dims"
        )
    if mask_2d.numel() == 0:
        raise ValueError("mask must not be empty")
    return mask_2d.bool()


def _validate_handle_points(handle_points, target_points):
    """Check shapes and finiteness. Points may lie outside the mask."""
    if handle_points.dim() != 2 or handle_points.shape[-1] != 2:
        raise ValueError(
            f"handle_points must have shape [N, 2], got {tuple(handle_points.shape)}"
        )
    if target_points.shape != handle_points.shape:
        raise ValueError(
            "target_points must have the same shape [N, 2] as handle_points, "
            f"got {tuple(target_points.shape)} vs {tuple(handle_points.shape)}"
        )
    if handle_points.numel() and not torch.isfinite(handle_points).all().item():
        raise ValueError("handle_points contains non-finite values")
    if target_points.numel() and not torch.isfinite(target_points).all().item():
        raise ValueError("target_points contains non-finite values")


def _predict_depth_map(depth_predictor, source_image, latent_H, latent_W, device):
    """Baseline depth preprocessing, with a constant-depth guard.

    This is exactly the original pipeline for normal images: BGR conversion,
    bilinear resize to the latent grid, and min-max normalization. A constant
    depth map would divide by zero in the baseline, so it is mapped to zeros.
    """
    source_image = np.asarray(source_image)
    if source_image.ndim == 2:
        raw_img = cv2.cvtColor(source_image, cv2.COLOR_GRAY2BGR)
    elif source_image.ndim == 3 and source_image.shape[-1] == 4:
        raw_img = cv2.cvtColor(source_image, cv2.COLOR_RGBA2BGR)
    else:
        raw_img = cv2.cvtColor(source_image, cv2.COLOR_RGB2BGR)

    depth_map = depth_predictor.infer_image(raw_img)  # HxW raw depth map
    depth_map = np.asarray(depth_map, dtype=np.float32)
    depth_map = cv2.resize(
        depth_map, (latent_W, latent_H), interpolation=cv2.INTER_LINEAR
    )
    depth_t = torch.from_numpy(np.ascontiguousarray(depth_map)).to(
        device=device, dtype=torch.float32
    )
    if not torch.isfinite(depth_t).all().item():
        raise ValueError("depth predictor returned non-finite values")

    depth_min = depth_t.min()
    depth_max = depth_t.max()
    span = depth_max - depth_min
    if not torch.isfinite(span).item() or float(span.item()) <= 1e-12:
        return torch.zeros_like(depth_t)
    return (depth_t - depth_min) / span


def _handle_residuals(flow, handle_points, target_points, mask_bool):
    """Return flow(anchor) - (target - handle) for every handle.

    ``None`` is stored for handles outside the latent grid; ``in_mask`` marks
    whether the rounded anchor cell is inside the editable mask.
    """
    latent_H, latent_W = mask_bool.shape
    residuals = []
    in_mask = []
    for i in range(handle_points.shape[0]):
        x = int(round(float(handle_points[i, 0].item())))
        y = int(round(float(handle_points[i, 1].item())))
        if 0 <= x < latent_W and 0 <= y < latent_H:
            residual = (
                flow[y, x] - (target_points[i] - handle_points[i])
            ).detach().float().cpu()
            residuals.append([float(residual[0]), float(residual[1])])
            in_mask.append(bool(mask_bool[y, x].item()))
        else:
            residuals.append(None)
            in_mask.append(False)
    return residuals, in_mask


def _empty_diagnostics(partition_mode):
    return {
        "mode": partition_mode,
        "weights": None,
        "handle_residuals": [],
        "handle_residual_in_mask": [],
        "per_handle_R": [],
        "per_handle_gamma": [],
        "per_handle_active": [],
        "per_handle_assigned_pixels": [],
        "weights_sum_min": 0.0,
        "weights_sum_max": 0.0,
        "zero_field_pixels": 0,
        "cancellation_pixels": 0,
        "mask_pixels": 0,
        "inactive_handles": [],
    }


def _compute_absolute_flow(
    handle_points,
    target_points,
    depth_map,
    mask_bool,
    masked_coords,
    assignments,
    pixel_grid,
    gamma_ratio,
    upper_scale,
    lower_scale,
    alpha,
    beta,
    scale,
    device,
):
    """Original GeoDrag conflict-free partition (bit-compatible path)."""
    latent_H, latent_W = mask_bool.shape
    N = handle_points.shape[0]
    flow = torch.zeros(latent_H, latent_W, 2, device=device)
    weights = torch.zeros(N, latent_H, latent_W, device=device)
    if masked_coords.numel() > 0:
        weights[assignments, masked_coords[:, 0], masked_coords[:, 1]] = 1.0

    per_R = []
    per_gamma = []
    per_active = []
    per_assigned = []
    warnings_list = []

    for i in range(N):
        sub_mask = torch.zeros(latent_H, latent_W, dtype=torch.bool, device=device)
        indices_i = masked_coords[assignments == i]
        per_assigned.append(int(indices_i.shape[0]))
        if indices_i.numel() == 0:
            # Empty Voronoi cell (e.g. duplicate handles). The baseline
            # crashes here; skip the handle and leave its cell unmoved.
            per_R.append(None)
            per_gamma.append(None)
            per_active.append(False)
            continue
        sub_mask[indices_i[:, 0], indices_i[:, 1]] = True

        handle = handle_points[i]
        target = target_points[i]
        O, R = get_circle(mask=sub_mask.unsqueeze(0).unsqueeze(0))
        gamma = gamma_ratio * 2 * R
        per_R.append(float(R.item()))
        per_gamma.append(float(gamma.item()))

        direction = target - handle
        if direction.norm() < 1e-4:
            per_active.append(False)
            continue
        per_active.append(True)

        pixel_distance_from_handle = torch.norm(
            pixel_grid - handle[None, None, :], dim=-1
        )

        DF_weight_plane = plane_aware_influence_fun(
            handle,
            sub_mask,
            latent_H,
            latent_W,
            O,
            R,
            beta,
            device,
            mode='linear',
        )

        DF_weight_depth = geometry_aware_influence_fun(
            depth_map,
            sub_mask,
            handle,
            upper_scale,
            lower_scale,
            alpha=alpha,
            mode='linear',
        )

        lambda_fusion = pixel_distance_from_handle / (
            pixel_distance_from_handle + gamma + 1e-6
        )
        DF_weight_fusion = (
            (1 - lambda_fusion) * DF_weight_plane
            + lambda_fusion * DF_weight_depth
        )

        direction = direction.view(1, 1, 2)
        move_vector = DF_weight_fusion.unsqueeze(-1) * direction * scale
        flow[sub_mask] = move_vector[sub_mask]

    return flow, weights, per_R, per_gamma, per_active, per_assigned, warnings_list


def _compute_full_mask_flow(
    handle_points,
    target_points,
    depth_map,
    mask_bool,
    masked_coords,
    assignments,
    pixel_grid,
    gamma_ratio,
    upper_scale,
    lower_scale,
    alpha,
    beta,
    scale,
    device,
    mode,
    fusion_eps,
):
    """Shared full-mask per-handle fields + hard/soft aggregation.

    Each handle's field is evaluated over the whole mask. The circle ``O, R``
    (and therefore ``gamma``) is still derived from that handle's original
    nearest-assignment Voronoi cell whenever that cell is non-empty, which is
    what keeps the depth/plane formulas and per-handle gamma identical to the
    baseline. An empty cell (duplicate handles) falls back to the full-mask
    circle so the handle remains well-defined.
    """
    latent_H, latent_W = mask_bool.shape
    N = handle_points.shape[0]
    directions = target_points - handle_points
    direction_norms = directions.norm(dim=-1)
    active = direction_norms >= 1e-4

    per_R = []
    per_gamma = []
    per_assigned = []
    fields = torch.zeros(N, latent_H, latent_W, 2, device=device)

    for i in range(N):
        indices_i = masked_coords[assignments == i]
        per_assigned.append(int(indices_i.shape[0]))
        if indices_i.numel() > 0:
            sub_mask = torch.zeros(
                latent_H, latent_W, dtype=torch.bool, device=device
            )
            sub_mask[indices_i[:, 0], indices_i[:, 1]] = True
            O, R = get_circle(mask=sub_mask.unsqueeze(0).unsqueeze(0))
        else:
            O, R = get_circle(mask=mask_bool.unsqueeze(0).unsqueeze(0))
        gamma = gamma_ratio * 2 * R
        per_R.append(float(R.item()))
        per_gamma.append(float(gamma.item()))

        if not bool(active[i].item()):
            continue

        handle = handle_points[i]
        pixel_distance_from_handle = torch.norm(
            pixel_grid - handle[None, None, :], dim=-1
        )
        DF_weight_plane = plane_aware_influence_fun(
            handle,
            mask_bool,
            latent_H,
            latent_W,
            O,
            R,
            beta,
            device,
            mode='linear',
        )
        DF_weight_depth = geometry_aware_influence_fun(
            depth_map,
            mask_bool,
            handle,
            upper_scale,
            lower_scale,
            alpha=alpha,
            mode='linear',
        )
        lambda_fusion = pixel_distance_from_handle / (
            pixel_distance_from_handle + gamma + 1e-6
        )
        weight = (
            (1 - lambda_fusion) * DF_weight_plane
            + lambda_fusion * DF_weight_depth
        )
        fields[i] = weight.unsqueeze(-1) * directions[i].view(1, 1, 2) * scale

    dist_to_handles = torch.norm(
        pixel_grid.unsqueeze(0) - handle_points[:, None, None, :], dim=-1
    )  # [N, H, W]

    if mode == "full_mask_hard":
        # Hard nearest-handle control. Inactive handles keep zero fields, so
        # their Voronoi cells stay motionless exactly like the baseline.
        nearest = dist_to_handles.argmin(dim=0)
        weights = F.one_hot(nearest, num_classes=N).permute(2, 0, 1).float()
    else:  # fusion
        inv_sq = 1.0 / (dist_to_handles.pow(2) + float(fusion_eps))
        inv_sq = inv_sq * active.view(N, 1, 1).to(inv_sq.dtype)

        if bool(active.any().item()):
            active_dist = dist_to_handles.clone()
            active_dist[~active] = torch.finfo(active_dist.dtype).max
            nearest = active_dist.argmin(dim=0)
            nearest_dist = active_dist.min(dim=0).values
            exact_anchor = (nearest_dist <= _ANCHOR_TOL) & mask_bool
            one_hot = (
                F.one_hot(nearest, num_classes=N)
                .permute(2, 0, 1)
                .to(inv_sq.dtype)
            )
            inv_sq = torch.where(
                exact_anchor.unsqueeze(0), one_hot, inv_sq
            )

        denom = inv_sq.sum(dim=0, keepdim=True)
        weights = torch.where(
            denom > 0,
            inv_sq / denom.clamp_min(float(fusion_eps)),
            torch.zeros_like(inv_sq),
        )

    weights = weights * mask_bool.to(weights.dtype)
    flow = (weights.unsqueeze(-1) * fields).sum(dim=0)
    flow = flow * mask_bool.to(flow.dtype).unsqueeze(-1)

    # Degeneracy counters (diagnostics only; no effect on the flow).
    field_present = (fields.norm(dim=-1) > 0).any(dim=0)
    zero_field_pixels = int((mask_bool & ~field_present).sum().item())
    weighted_magnitude = (weights * fields.norm(dim=-1)).sum(dim=0)
    flow_magnitude = flow.norm(dim=-1)
    cancellation = (
        mask_bool
        & (weighted_magnitude > 1e-8)
        & (flow_magnitude <= 1e-6 * weighted_magnitude)
    )
    cancellation_pixels = int(cancellation.sum().item())

    return (
        flow,
        weights,
        fields,
        per_R,
        per_gamma,
        active,
        per_assigned,
        zero_field_pixels,
        cancellation_pixels,
    )


# Displacement field computation
def displacement_field_computation(
    depth_predictor,
    source_image,
    mask,
    handle_points,
    target_points,
    gamma_ratio=0.5,
    upper_scale=5,
    lower_scale=1e-5,
    alpha=1.0,
    beta=1.0,
    scale=1,
    partition_mode="absolute",
    fusion_eps=1e-6,
    depth_map=None,
    return_diagnostics=False,
    **kwargs
):
    """Compute the displacement field based on user-defined point drags.

    The default ``partition_mode="absolute"`` is the original GeoDrag
    conflict-free partition and is what Run and the CLI use. The Compare
    button selects ``full_mask_hard`` or ``fusion`` explicitly.

    Args:
        depth_predictor: The depth prediction model (Depth Anything V2).
        source_image (Float[np.ndarray, 'H W C']): Source image.
        mask (Bool[torch.Tensor, '1 1 H W']): Region of interest.
        handle_points (Float[torch.Tensor, 'N 2']): Handle points, (x, y).
        target_points (Float[torch.Tensor, 'N 2']): Target points, (x, y).
        gamma_ratio (float): Gamma ratio (baseline formula ``gamma_ratio*2*R``).
        upper_scale, lower_scale (float): Depth-influence clamp bounds.
        alpha (float): Depth exponent in ``(depth/d_h)**alpha``.
        beta (float): Plane-influence exponent.
        scale (float): Overall displacement scale.
        partition_mode (str): ``"absolute"`` (default), ``"full_mask_hard"``
            or ``"fusion"``. Single-handle inputs use the absolute path for
            all modes, so the three modes are exactly identical.
        fusion_eps (float): Positive stabilizer for inverse-square weights.
        depth_map (Float[torch.Tensor, 'H W'], optional): Pre-normalized
            latent depth map. When provided the depth predictor is not called;
            the Compare flow uses this to share one depth map across modes.
        return_diagnostics (bool): Also return a diagnostics dict.

    Returns:
        Float[torch.Tensor, 'H W 2']: Displacement field in latent cells.
        When ``return_diagnostics`` is True: ``(flow, diagnostics)``.
    """
    _validate_partition_mode(partition_mode)
    try:
        fusion_eps = float(fusion_eps)
    except (TypeError, ValueError):
        raise ValueError(f"fusion_eps must be a finite number > 0, got {fusion_eps!r}")
    if not math.isfinite(fusion_eps) or fusion_eps <= 0.0:
        raise ValueError(f"fusion_eps must be a finite number > 0, got {fusion_eps!r}")

    device = mask.device if torch.is_tensor(mask) else torch.device("cpu")
    mask_bool = _as_2d_bool_mask(mask).to(device)
    latent_H, latent_W = mask_bool.shape

    if not torch.is_tensor(handle_points):
        handle_points = torch.as_tensor(handle_points, device=device)
    else:
        handle_points = handle_points.to(device)
    if not torch.is_tensor(target_points):
        target_points = torch.as_tensor(target_points, device=device)
    else:
        target_points = target_points.to(device)
    handle_points = handle_points.float()
    target_points = target_points.float()
    _validate_handle_points(handle_points, target_points)

    if depth_map is None:
        if depth_predictor is None:
            raise ValueError("depth_predictor is required when depth_map is not given")
        depth_map = _predict_depth_map(
            depth_predictor, source_image, latent_H, latent_W, device
        )
    else:
        depth_map = torch.as_tensor(depth_map, device=device, dtype=torch.float32)
        if depth_map.shape != (latent_H, latent_W):
            raise ValueError(
                "depth_map must match the mask latent size "
                f"{(latent_H, latent_W)}, got {tuple(depth_map.shape)}"
            )
        if not torch.isfinite(depth_map).all().item():
            raise ValueError("depth_map contains non-finite values")

    yy, xx = torch.meshgrid(
        torch.arange(latent_H, device=device),
        torch.arange(latent_W, device=device),
        indexing='ij',
    )
    pixel_grid = torch.stack([xx, yy], dim=-1).float()  # [H, W, 2] (x, y)

    N = handle_points.shape[0]
    flow = torch.zeros(latent_H, latent_W, 2, device=device)
    masked_coords = mask_bool.nonzero(as_tuple=False)  # [M, 2] -> (y, x)

    if N == 0 or masked_coords.numel() == 0:
        diagnostics = _empty_diagnostics(partition_mode)
        diagnostics["mask_pixels"] = int(mask_bool.sum().item())
        if return_diagnostics:
            return flow, diagnostics
        return flow

    coords_xy = masked_coords[:, [1, 0]].float().to(device)  # [M, 2] (x, y)
    distances = torch.norm(
        coords_xy[:, None, :] - handle_points[None, :, :], dim=-1
    )
    assignments = torch.argmin(distances, dim=-1)  # [M], ties keep first

    # Single handle: all modes share the original path, making them exactly
    # identical by construction.
    if partition_mode == "absolute" or N == 1:
        (
            flow,
            weights,
            per_R,
            per_gamma,
            per_active,
            per_assigned,
            _,
        ) = _compute_absolute_flow(
            handle_points,
            target_points,
            depth_map,
            mask_bool,
            masked_coords,
            assignments,
            pixel_grid,
            gamma_ratio,
            upper_scale,
            lower_scale,
            alpha,
            beta,
            scale,
            device,
        )
        fields = None
        zero_field_pixels = 0
        cancellation_pixels = 0
    else:
        (
            flow,
            weights,
            fields,
            per_R,
            per_gamma,
            active,
            per_assigned,
            zero_field_pixels,
            cancellation_pixels,
        ) = _compute_full_mask_flow(
            handle_points,
            target_points,
            depth_map,
            mask_bool,
            masked_coords,
            assignments,
            pixel_grid,
            gamma_ratio,
            upper_scale,
            lower_scale,
            alpha,
            beta,
            scale,
            device,
            partition_mode,
            fusion_eps,
        )
        per_active = [bool(v.item()) for v in active]

    if not torch.isfinite(flow).all().item():
        raise ValueError(
            f"displacement field for mode {partition_mode!r} contains "
            "non-finite values"
        )

    if not return_diagnostics:
        return flow

    residuals, residual_in_mask = _handle_residuals(
        flow, handle_points, target_points, mask_bool
    )
    weights_on_mask = weights * mask_bool.to(weights.dtype).unsqueeze(0)
    if mask_bool.any():
        weight_sum = weights_on_mask.sum(dim=0)[mask_bool]
        weights_sum_min = float(weight_sum.min().item())
        weights_sum_max = float(weight_sum.max().item())
    else:
        weights_sum_min = 0.0
        weights_sum_max = 0.0

    diagnostics = {
        "mode": partition_mode,
        "weights": weights.detach().float().cpu(),
        "fields": (
            None if fields is None else fields.detach().float().cpu()
        ),
        "handle_residuals": residuals,
        "handle_residual_in_mask": residual_in_mask,
        "per_handle_R": per_R,
        "per_handle_gamma": per_gamma,
        "per_handle_active": per_active,
        "per_handle_assigned_pixels": per_assigned,
        "weights_sum_min": weights_sum_min,
        "weights_sum_max": weights_sum_max,
        "zero_field_pixels": zero_field_pixels,
        "cancellation_pixels": cancellation_pixels,
        "mask_pixels": int(mask_bool.sum().item()),
        "inactive_handles": [
            i for i, flag in enumerate(per_active) if not flag
        ],
    }
    return flow, diagnostics

# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = #
# = = = = = = = = = = = = interpolation = = = = = = = = = = = = #
# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = #
"""
There are two interpolation functions implemented here:

1. **BNNI interpolation (dynamic version)**  
   This is the original algorithm used in FastDrag.  
   It updates each position dynamically, meaning that once a value is
   interpolated and written back into the tensor, it can immediately
   serve as a valid neighbor for subsequent positions. This ensures
   that the interpolation respects sequential dependencies.

2. **Vectorized interpolation (static version)**  
   This re-implements the interpolation in a fully vectorized way.  
   Instead of updating values position by position, it computes the
   nearest neighbors and interpolation weights for the entire grid
   in a single pass, and then updates all missing positions at once.
   This breaks the sequential dependency: newly interpolated values
   are not reused within the same pass.  

NOTE: As a result, the two methods are *not numerically equivalent*.
However, the vectorized version is much faster in practice, at the
cost of deviating from the exact original FastDrag interpolation
semantics.
"""

def interpolation_dynamic(x, ori_x, appeared_mask=None):
    """Dynamic interpolation for missing values in the input tensor.

    Args:
        x (Float[Tensor, 'B C N M']): The input tensor with potential missing values.
        ori_x (Float[Tensor, 'B C N M']): The original tensor for reference.
        appeared_mask (Bool[Tensor, 'N M'], optional): A mask indicating which values have appeared. Defaults to None.

    Returns:
        Float[Tensor, 'B C N M']: The interpolated tensor.
        Bool[Tensor, 'N M']: A mask indicating which positions were interpolated.
    
    NOTE: This interpolation method dynamically updates the tensor,
    meaning that once a value is interpolated and written back into the tensor,
    it can immediately serve as a valid neighbor for subsequent positions. This ensures
    that the interpolation respects sequential dependencies. However, this also means that
    the order of processing can affect the results, and the time overhead is higher than static methods (interpolation_static).
    """

    assert x.dim() == 4, "Input tensor x should have shape (B, C, N, M)"
    assert x.shape == ori_x.shape
    batch_size, channels, N, M = x.shape 
    device = x.device
    appeared_mask = appeared_mask.squeeze().bool() if appeared_mask is not None else torch.zeros((N, M), dtype=torch.bool, device=device)
    mask = (x[:, 0] == 0)  # Shape: (batch_size, N, M)
    
    for b in range(batch_size):
        zero_positions = (x[b, 0] == 0)

        for i in range(N):
            for j in range(M):
                if zero_positions[i, j]:
                    values = []  
                    weights = [] 
                    
                    use_ori = appeared_mask[i, j]
                    ref_source = ori_x if use_ori else x
                    # Search in four directions
                    for k in range(1, j + 1): 
                        if j - k >= 0 and ref_source[b, 0, i, j - k] != 0:
                            values.append(ref_source[b, :, i, j - k])
                            weights.append(1 / k)
                            break

                    for k in range(1, M - j):
                        if j + k < M and ref_source[b, 0, i, j + k] != 0:
                            values.append(ref_source[b, :, i, j + k])
                            weights.append(1 / k)
                            break

                    for k in range(1, i + 1):
                        if i - k >= 0 and ref_source[b, 0, i - k, j] != 0:
                            values.append(ref_source[b, :, i - k, j])
                            weights.append(1 / k)
                            break

                    for k in range(1, N - i):
                        if i + k < N and ref_source[b, 0, i + k, j] != 0:
                            values.append(ref_source[b, :, i + k, j])
                            weights.append(1 / k)
                            break

                    if weights:
                        total_weight = sum(weights)
                        interpolated_value = sum(w * v for w, v in zip(weights, values)) / total_weight
                        x[b, :, i, j] = interpolated_value

    return x, mask

def interpolation_static(x, ori_x, appeared_mask=None):
    """Static interpolation method for filling missing values in the input tensor.
    
     Args:
        x (Float[Tensor, 'B C N M']): The input tensor with potential missing values.
        ori_x (Float[Tensor, 'B C N M']): The original tensor for reference.
        appeared_mask (Bool[Tensor, 'N M'], optional): A mask indicating which values have appeared. Defaults to None.

    Returns:
        Float[Tensor, 'B C N M']: The interpolated tensor.
        Bool[Tensor, 'N M']: A mask indicating which positions were interpolated.
        
    NOTE: This interpolation method is fully vectorized, meaning that it computes the nearest neighbors
    and interpolation weights for the entire grid in a single pass, and then updates all missing positions
    at once. This breaks the sequential dependency: newly interpolated values are not reused within the
    same pass. As a result, the method is faster than dynamic methods (interpolation_dynamic), but the results may differ.
    """
    assert x.dim() == 4, "Input tensor x should have shape (B, C, N, M)"
    assert x.shape == ori_x.shape
    batch_size, channels, N, M = x.shape 
    device = x.device
    appeared_mask = appeared_mask.squeeze().bool() if appeared_mask is not None else torch.zeros((N, M), dtype=torch.bool, device=device)
    mask = (x[:, 0] == 0)  # Shape: (batch_size, N, M)

    for b in range(batch_size):
        zero_positions = (x[b, 0] == 0)
        ref = torch.where(appeared_mask.unsqueeze(0), ori_x[b], x[b])  # (C,N,M)
        nz = ref[0] != 0  

        idx = torch.arange(M, device=device).view(1, M).expand(N, M)
        left_idx = torch.where(nz, idx, -1)
        left_idx = torch.cummax(left_idx, dim=1).values
        right_idx = torch.where(nz, idx, -1)
        right_idx = torch.flip(torch.cummax(torch.flip(right_idx, [1]), dim=1).values, [1])
        right_idx = torch.where(right_idx < 0, -1, right_idx)

        idy = torch.arange(N, device=device).view(N, 1).expand(N, M)
        up_idx = torch.where(nz, idy, -1)
        up_idx = torch.cummax(up_idx, dim=0).values
        down_idx = torch.where(nz, idy, -1)
        down_idx = torch.flip(torch.cummax(torch.flip(down_idx, [0]), dim=0).values, [0])
        down_idx = torch.where(down_idx < 0, -1, down_idx)

        left_val  = ref[:, torch.arange(N)[:, None], left_idx.clamp(0)]
        right_val = ref[:, torch.arange(N)[:, None], right_idx.clamp(0)]
        up_val    = ref[:, up_idx.clamp(0), torch.arange(M)]
        down_val  = ref[:, down_idx.clamp(0), torch.arange(M)]

        j = idx
        i = idy
        wl = 1.0 / (j - left_idx).clamp(min=0).float()
        wr = 1.0 / (right_idx - j).clamp(min=0).float()
        wu = 1.0 / (i - up_idx).clamp(min=0).float()
        wd = 1.0 / (down_idx - i).clamp(min=0).float()
        wl = torch.nan_to_num(wl, nan=0.0, posinf=0.0, neginf=0.0)
        wr = torch.nan_to_num(wr, nan=0.0, posinf=0.0, neginf=0.0)
        wu = torch.nan_to_num(wu, nan=0.0, posinf=0.0, neginf=0.0)
        wd = torch.nan_to_num(wd, nan=0.0, posinf=0.0, neginf=0.0)

        num = wl.unsqueeze(0) * left_val + wr.unsqueeze(0) * right_val + \
              wu.unsqueeze(0) * up_val   + wd.unsqueeze(0) * down_val
        W = wl + wr + wu + wd

        interp = (num / W.clamp(min=1e-6).unsqueeze(0))
        x[b, :, zero_positions] = interp[:, zero_positions].to(x.dtype)


    return x, mask

INTERPOLATION_FUNCS = {
    "dynamic": interpolation_dynamic,
    "static": interpolation_static,
}

# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = #
# = = = = = = = = = = = Latent Relocation = = = = = = = = = = = #
# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = #
from tqdm import tqdm
def judge_edge(point_tuple,invert_code_d):
    y,x = point_tuple[0],point_tuple[1]
    max_y,max_x = invert_code_d.shape[2],invert_code_d.shape[3]
    y = 0 if y<0 else y
    x = 0 if x<0 else x
    y = int(max_y-1) if y>max_y-1 else y
    x = int(max_x-1) if x>max_x-1 else x
    new_point_tuple = (y,x)
    return new_point_tuple

def latent_relocation(
    depth_predictor,
    original_img_np: np.ndarray,
    invert_code: torch.Tensor,
    handle_points: torch.Tensor,
    target_points: torch.Tensor,
    mask: torch.Tensor,
    fill_mode='interpolation',
    interpolation_model='static',
    relocation_model='first-win',
    gamma_ratio=1.0,
    upper_scale=5,
    lower_scale=1e-5,
    alpha=1.0,
    beta=1.0,
    scale=1.0,
    tau=1.0,
    appeared_mask=None,
    flow=None,
):
    """Compute the updated latent code based on user-defined point drags.
    
    Args:
        depth_predictor: The depth prediction model. In our experiments, we use Depth Anything V2.
        original_img_np (Float[np.ndarray, 'H W C']): The original image in numpy array format.
        invert_code (Float[torch.Tensor, '1 C H W']): The inverted latent code.
        handle_points (Float[torch.Tensor, 'N 2']): List of handle points.
        target_points (Float[torch.Tensor, 'N 2']): List of target points.
        mask (Bool[torch.Tensor, '1 C H W']): The mask indicating the region of interest.
        fill_mode (str): The fill mode for the mask region. Defaults to 'interpolation'.
        interpolation_model (str): The interpolation model to use. Defaults to 'static'.
        relocation_model (str): The relocation model to use. Defaults to 'first-win'.
        gamma_ratio (float): The gamma ratio for displacement field computation. Defaults to 1.0.
        upper_scale (float): The upper scale for geometry-aware influence function. Defaults to 5.
        lower_scale (float): The lower scale for geometry-aware influence function. Defaults to 1e-5.
        alpha (float): The alpha parameter for geometry-aware influence function. Defaults to 1.0.
        beta (float): The beta parameter for plane-aware influence function. Defaults to 1.0.
        scale (float): The overall scale for the displacement field. Defaults to 1.0. 
        tau (float): The temperature parameter for softmax-merge relocation model. Defaults to 1.0.
        appeared_mask (Bool[torch.Tensor, '1 C H W']): The mask indicating which values have appeared. Defaults to None.
        flow (Float[torch.Tensor, 'H W 2'], optional): Precomputed displacement
            field. When provided, the depth predictor is not called and the
            supplied field is used verbatim. This lets Compare reuse one
            already-computed field per mode.

    Returns:
        Float[torch.Tensor, '1 C H W']: The updated latent code after relocation.
        Bool[torch.Tensor, '1 C H W']: The interpolation mask indicating which positions were interpolated.

    """ 
    
    # displacement field computation
    if flow is None:
        DF = displacement_field_computation(
            depth_predictor,
            original_img_np,
            mask,
            handle_points,
            target_points,
            gamma_ratio=gamma_ratio,
            upper_scale=upper_scale,
            lower_scale=lower_scale,
            alpha=alpha,
            beta=beta,
            scale=scale
        )
    else:
        DF = flow

    # latent relocation
    invert_code_d = copy.deepcopy(invert_code)
    if fill_mode == 'ori':
        pass
    elif fill_mode in ['0', 'interpolation']:
        invert_code_d[(mask > 0).repeat(1,4,1,1)] = 0
    elif fill_mode == "random":
        invert_code_d[(mask > 0).repeat(1,4,1,1)] = torch.rand_like(invert_code_d)[(mask > 0).repeat(1,4,1,1)].to(device=invert_code_d.device)
    else:
        raise NotImplementedError(f"fill_mode {fill_mode} not supported")

    index_1 = torch.nonzero(mask) 
    C = index_1[:, -2:]
    move_vector = DF[C[:, 0], C[:, 1]]   
    move_vector = move_vector.flip(-1)    
    point_new = torch.round(C + move_vector).long()   
    H, W = invert_code.shape[-2:]
    point_new[:, 0] = point_new[:, 0].clamp(0, H-1)
    point_new[:, 1] = point_new[:, 1].clamp(0, W-1)
    
    # relocation model
    # NOTE: first-win is the default model used in GeoDrag.
    if relocation_model in ['first-win', 'last-win']:
        idx_dst = (point_new[:, 0] * W + point_new[:, 1])
        sorted_idx = torch.argsort(idx_dst, stable=True) if relocation_model == 'first-win'\
            else torch.argsort(idx_dst, stable=True, descending=True)
            
        idx_sorted = idx_dst[sorted_idx]
        
        keep_sorted = torch.ones_like(idx_sorted, dtype=torch.bool)
        keep_sorted[1:] = idx_sorted[1:] != idx_sorted[:-1]
        keep = torch.zeros_like(keep_sorted)
        
        keep[sorted_idx] = keep_sorted
        point_new = point_new[keep]
        C = C[keep]
        invert_code_d[:, :, point_new[:, 0], point_new[:, 1]] = invert_code[:, :, C[:, 0], C[:, 1]] 
    elif relocation_model == 'mean-merge':
        idx_src = (C[:, 0] * W + C[:, 1]).long()                 # [N]
        idx_dst = (point_new[:, 0] * W + point_new[:, 1]).long()  # [N]
        B, Cc, H, W = invert_code.shape
        vals = invert_code.view(B, Cc, H * W)[:, :, idx_src]
        vals_bc = vals.reshape(B * Cc, -1)
        
        sum_bc = torch.zeros(B * Cc, H * W, device=vals.device, dtype=vals.dtype)
        idx_dst_row = idx_dst.unsqueeze(0).expand(B * Cc, -1)  # [B*Cc, N]
        sum_bc.scatter_add_(1, idx_dst_row, vals_bc)
        
        count = torch.zeros(H * W, device=vals.device, dtype=vals.dtype)
        count.scatter_add_(0, idx_dst, torch.ones_like(idx_dst, dtype=vals.dtype))
        
        idx_unique = torch.unique(idx_dst)
        
        avg_bc = sum_bc[:, idx_unique] / count[idx_unique].clamp_min(1)
        out = invert_code_d.view(B * Cc, H * W)
        out[:, idx_unique] = avg_bc
        invert_code_d = out.view(B, Cc, H, W)
    elif relocation_model == 'softmax-merge':
        idx_src = (C[:, 0] * W + C[:, 1]).long()                 # [N]
        idx_dst = (point_new[:, 0] * W + point_new[:, 1]).long()  # [N]
        B, Cc, H, W = invert_code.shape
        
        disp = (point_new - C).float()                 # [N,2]
        score = - disp.norm(dim=1) / tau
        
        neg_inf = torch.finfo(score.dtype).min
        group_max = torch.full((H * W,), neg_inf, device=score.device, dtype=score.dtype)
        group_max.scatter_reduce_(0, idx_dst, score, reduce="amax", include_self=True)  # [H*W]
        score_centered = score - group_max[idx_dst]  # [N]
        
        w = torch.exp(score_centered).to(invert_code.dtype)       # [N]
        
        vals = invert_code.view(B, Cc, H * W)[:, :, idx_src]      # [B, Cc, N]
        vals_bc = (vals * w).reshape(B * Cc, -1)                  # [B*Cc, N]

        sum_bc = torch.zeros(B * Cc, H * W, device=vals.device, dtype=vals.dtype)
        sum_bc.scatter_add_(1, idx_dst.unsqueeze(0).expand(B * Cc, -1), vals_bc)

        w_sum = torch.zeros(H * W, device=vals.device, dtype=vals.dtype)
        w_sum.scatter_add_(0, idx_dst, w)
        
        idx_unique = torch.unique(idx_dst)
        out = invert_code_d.view(B * Cc, H * W)
        out[:, idx_unique] = sum_bc[:, idx_unique] / w_sum[idx_unique].clamp_min(1e-6)
        invert_code_d = out.view(B, Cc, H, W)
    elif relocation_model == 'overwrite':
        invert_code_d[:, :, point_new[:, 0], point_new[:, 1]] = invert_code[:, :, C[:, 0], C[:, 1]]
        
    invert_code_d, interpolation_mask = INTERPOLATION_FUNCS[interpolation_model](invert_code_d, invert_code, appeared_mask=appeared_mask)
    
    return invert_code_d, interpolation_mask

def run_drag(
    diffusion_model,
    depth_predictor,
    model_input,
    configs,
    lora_path,
    *,
    device=torch.device('cuda'),
    dtype=torch.float16,
):  
    """Run the drag operation.

    Args:
        diffusion_model: The diffusion model to use.
        depth_predictor: The depth prediction model.
        model_input (dict): The input dictionary containing:
            - 'original_image' (Float[torch.Tensor, '1 C H W']): The original image tensor.
            - 'prompt' (List[str]): The text prompt.
            - 'mask' (Bool[torch.Tensor, '1 1 H W']): The mask tensor.
            - 'handle_points' (Float[torch.Tensor, 'N 2']): The handle points tensor.
            - 'target_points' (Float[torch.Tensor, 'N 2']): The target points tensor.
            - 'image' (Float[np.ndarray, 'H W C']): The original image in numpy array format.
        configs (dict): The configuration dictionary containing:
            - 'n_inference_step' (int): Number of inference steps.
            - 'n_actual_inference_step' (int): Number of actual inference steps.
            - 'guidance_scale' (float): The guidance scale.
            - 'eta' (float): The eta parameter for DDIM.
            - 'gamma' (float): The gamma ratio for displacement field computation.
            - 'upper_scale' (float): The upper scale for geometry-aware influence function.
            - 'lower_scale' (float): The lower scale for geometry-aware influence function.
            - 'alpha' (float): The alpha parameter for geometry-aware influence function.
            - 'beta' (float): The beta parameter for plane-aware influence function.
            - 'points_scale' (float): The overall scale for the displacement field.
            - 'fill_mode' (str): The fill mode for the mask region.
            - 'interpolation_model' (str): The interpolation model to use.
        lora_path (str): The path to the LoRA weights. If None, no LoRA is applied.
        device (torch.device, optional): The device to use. Defaults to torch.device('cuda').
        dtype (torch.dtype, optional): The data type to use. Defaults to torch.float16.
    
    Returns:
        Float[torch.Tensor, '1 C H W']: The generated image tensor after drag operation
    """
    if lora_path is not None and lora_path != '':
        print("applying lora: " + lora_path)
        diffusion_model.unet.load_attn_procs(lora_path)
    
    original_images = model_input['original_image'].to(device, dtype)
    text_embeddings = diffusion_model.get_text_embeddings(model_input['prompt']).to(device)
    mask = model_input['mask'].to(device)
    handle_points = model_input['handle_points'].to(device, dtype)
    target_points = model_input['target_points'].to(device, dtype)
    original_img_np = model_input['image']
    prompt = model_input['prompt']

    # ddim inversion with kv cache
    # In the inversion stage, we use the same number of steps as in the generation stage.
    # The key and value caches are stored in the attenion processors (see pipelines/modules/attention_processor.py).
    invert_code = diffusion_model.invert(
        original_images,
        prompt,
        text_embeddings=text_embeddings,
        guidance_scale=configs['guidance_scale'],
        num_inference_steps=configs['n_inference_step'],
        num_actual_inference_steps=configs['n_actual_inference_step'],)
    
    # latent relocation with geometry and spatial plane guidance
    updated_code, interpolation_mask = latent_relocation(
        depth_predictor,
        original_img_np,
        invert_code = invert_code,
        handle_points = handle_points,
        target_points = target_points,
        mask = mask,
        gamma_ratio = configs['gamma'],
        upper_scale = configs['upper_scale'],
        lower_scale = configs['lower_scale'],
        alpha = configs['alpha'],
        beta = configs['beta'],
        scale = configs['points_scale'],
        tau = configs['tau'],
        fill_mode = configs['fill_mode'],
        interpolation_model = configs['interpolation_model'],
        relocation_model = configs['relocation_model'],
    )

    # generate edited image
    torch.cuda.empty_cache()
    
    diffusion_model.scheduler.set_timesteps(configs['n_inference_step'])
    
    text_embeddings = text_embeddings.half()
    diffusion_model.unet = diffusion_model.unet.half()
    updated_code = updated_code.half()
    invert_code = invert_code.half()
    
    gen_image = diffusion_model(
        prompt=prompt,
        text_embeddings=text_embeddings,
        batch_size=1,
        latents=updated_code,
        guidance_scale=configs['guidance_scale'],
        num_inference_steps=configs['n_inference_step'],
        num_actual_inference_steps=configs['n_actual_inference_step'],
        eta=configs['eta'],
        mask=interpolation_mask
    )

    return gen_image


def run_drag_compare(
    diffusion_model,
    depth_predictor,
    model_input,
    configs,
    lora_path,
    *,
    modes=PARTITION_MODES,
    seed=0,
    device=torch.device('cuda'),
    dtype=torch.float16,
):
    """Run the original drag and both full-mask aggregations side by side.

    Fairness guarantees:
      * one DDIM inversion is computed and reused by every mode;
      * one depth map is predicted and reused by every mode;
      * every mode uses the exact same mask, handles and targets;
      * the sampling RNG is reset to ``seed`` before each generation.

    Args:
        diffusion_model: The DragPipeline.
        depth_predictor: Depth Anything V2.
        model_input (dict): Same input dict as :func:`run_drag`.
        configs (dict): Same config dict as :func:`run_drag`.
        lora_path (str): Optional LoRA path (applied once).
        modes (tuple[str]): Aggregation modes to run.
        seed (int | None): Seed used before every generation. Defaults to 0.
        device, dtype: Torch device / dtype.

    Returns:
        dict with ``modes``, ``flows``, ``diagnostics``, ``images``,
        ``updated_codes``, ``interpolation_masks`` and ``depth_map``.
    """
    modes = tuple(modes)
    if not modes:
        raise ValueError("At least one mode is required")
    for mode in modes:
        _validate_partition_mode(mode)

    if lora_path is not None and lora_path != '':
        print("applying lora: " + lora_path)
        diffusion_model.unet.load_attn_procs(lora_path)

    original_images = model_input['original_image'].to(device, dtype)
    text_embeddings = diffusion_model.get_text_embeddings(model_input['prompt']).to(device)
    mask = model_input['mask'].to(device)
    handle_points = model_input['handle_points'].to(device, dtype)
    target_points = model_input['target_points'].to(device, dtype)
    original_img_np = model_input['image']
    prompt = model_input['prompt']

    # Shared inversion latent.
    invert_code = diffusion_model.invert(
        original_images,
        prompt,
        text_embeddings=text_embeddings,
        guidance_scale=configs['guidance_scale'],
        num_inference_steps=configs['n_inference_step'],
        num_actual_inference_steps=configs['n_actual_inference_step'],
    )

    # Shared depth map (same normalization as the baseline).
    mask_2d = _as_2d_bool_mask(mask)
    latent_H, latent_W = mask_2d.shape
    depth_map = _predict_depth_map(
        depth_predictor, original_img_np, latent_H, latent_W, mask.device
    )

    flows = {}
    diagnostics = {}
    updated_codes = {}
    interpolation_masks = {}

    for mode in modes:
        flow, diag = displacement_field_computation(
            depth_predictor,
            original_img_np,
            mask,
            handle_points,
            target_points,
            gamma_ratio=configs['gamma'],
            upper_scale=configs['upper_scale'],
            lower_scale=configs['lower_scale'],
            alpha=configs['alpha'],
            beta=configs['beta'],
            scale=configs['points_scale'],
            partition_mode=mode,
            fusion_eps=configs.get('fusion_eps', 1e-6),
            depth_map=depth_map,
            return_diagnostics=True,
        )
        flows[mode] = flow
        diagnostics[mode] = diag
        updated_code, interpolation_mask = latent_relocation(
            depth_predictor,
            original_img_np,
            invert_code=invert_code,
            handle_points=handle_points,
            target_points=target_points,
            mask=mask,
            gamma_ratio=configs['gamma'],
            upper_scale=configs['upper_scale'],
            lower_scale=configs['lower_scale'],
            alpha=configs['alpha'],
            beta=configs['beta'],
            scale=configs['points_scale'],
            tau=configs['tau'],
            fill_mode=configs['fill_mode'],
            interpolation_model=configs['interpolation_model'],
            relocation_model=configs['relocation_model'],
            flow=flow,
        )
        updated_codes[mode] = updated_code
        interpolation_masks[mode] = interpolation_mask

    # Generate one final image per mode with identical sampling settings.
    torch.cuda.empty_cache()
    diffusion_model.scheduler.set_timesteps(configs['n_inference_step'])
    text_embeddings = text_embeddings.half()
    diffusion_model.unet = diffusion_model.unet.half()

    images = {}
    for mode in modes:
        if seed is not None:
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))
        images[mode] = diffusion_model(
            prompt=prompt,
            text_embeddings=text_embeddings,
            batch_size=1,
            latents=updated_codes[mode].half(),
            guidance_scale=configs['guidance_scale'],
            num_inference_steps=configs['n_inference_step'],
            num_actual_inference_steps=configs['n_actual_inference_step'],
            eta=configs['eta'],
            mask=interpolation_masks[mode],
        )

    return {
        'modes': list(modes),
        'flows': flows,
        'diagnostics': diagnostics,
        'images': images,
        'updated_codes': updated_codes,
        'interpolation_masks': interpolation_masks,
        'depth_map': depth_map,
        'seed': seed,
    }


# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = #
# = = = = = = = = = = Flow / image preview panels = = = = = = = #
# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = #

_HEADER_HEIGHT = 30


def _flow_to_numpy(flow):
    if torch.is_tensor(flow):
        flow = flow.detach().float().cpu().numpy()
    flow = np.asarray(flow, dtype=np.float32)
    if flow.ndim != 3 or flow.shape[-1] != 2:
        raise ValueError(f"flow must have shape (h, w, 2), got {flow.shape}")
    return np.nan_to_num(flow, nan=0.0, posinf=0.0, neginf=0.0)


def flow_magnitudes(flow):
    """Return the per-pixel flow magnitude as float32 numpy."""
    flow = _flow_to_numpy(flow)
    return np.hypot(flow[..., 0], flow[..., 1])


def _target_size(target_hw):
    if target_hw is None:
        raise ValueError("target_hw (height, width) is required")
    target_h, target_w = int(target_hw[0]), int(target_hw[1])
    if target_h <= 0 or target_w <= 0:
        raise ValueError(f"target_hw must be positive, got {target_hw!r}")
    return target_h, target_w


def flow_pixel_components(flow, target_hw):
    """Convert latent displacement components to image pixels.

    ``dx`` is scaled by ``target_W / latent_W`` and ``dy`` by
    ``target_H / latent_H`` separately, then both component maps are resampled
    to the target image grid.  This keeps non-square aspect ratios correct.
    The returned ``dy`` uses image coordinates (positive is down); no vertical
    flip is applied.
    """
    flow = _flow_to_numpy(flow)
    latent_h, latent_w = flow.shape[:2]
    target_h, target_w = _target_size(target_hw)
    scale_x = target_w / float(latent_w)
    scale_y = target_h / float(latent_h)
    dx = cv2.resize(
        flow[..., 0] * scale_x,
        (target_w, target_h),
        interpolation=cv2.INTER_LINEAR,
    )
    dy = cv2.resize(
        flow[..., 1] * scale_y,
        (target_w, target_h),
        interpolation=cv2.INTER_LINEAR,
    )
    return dx.astype(np.float32), dy.astype(np.float32)


def flow_pixel_magnitudes(flow, target_hw):
    """Return flow magnitude in image pixels on the target image grid."""
    dx, dy = flow_pixel_components(flow, target_hw)
    return np.hypot(dx, dy)


def _mask_to_target(mask, target_hw):
    """Resize the actual edit mask (nearest) to the target image grid."""
    target_h, target_w = _target_size(target_hw)
    if torch.is_tensor(mask):
        mask = mask.detach().float().cpu().numpy()
    mask_arr = np.asarray(mask)
    if mask_arr.ndim == 4:
        mask_arr = mask_arr[0, 0]
    elif mask_arr.ndim == 3:
        if mask_arr.shape[0] == 1:
            mask_arr = mask_arr[0]
        elif mask_arr.shape[1] == 1:
            mask_arr = mask_arr[:, 0]
        elif mask_arr.shape[-1] in (1, 3, 4):
            mask_arr = mask_arr[..., 0]
        else:
            mask_arr = mask_arr[0]
    if mask_arr.ndim != 2:
        raise ValueError(
            f"mask must be 2D after squeezing, got shape {np.asarray(mask).shape}"
        )
    if mask_arr.shape != (target_h, target_w):
        mask_arr = cv2.resize(
            mask_arr.astype(np.float32),
            (target_w, target_h),
            interpolation=cv2.INTER_NEAREST,
        )
    return mask_arr > 0.0


def _normalise_image(image, target_hw=None):
    image = np.asarray(image)
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.ndim == 3 and image.shape[-1] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    target_h, target_w = _target_size(target_hw or image.shape[:2])
    if image.shape[:2] != (target_h, target_w):
        image = cv2.resize(
            image, (target_w, target_h), interpolation=cv2.INTER_LINEAR
        )
    return image


_COLORBAR_WIDTH = 92


def render_flow_colorbar(height, max_magnitude):
    """Render a vertical turbo colorbar labelled in image pixels.

    Top is ``max_magnitude`` and bottom is zero.  The bar is intended to be
    concatenated to the right of the source RGB image, so its labels use the
    same pixel units as the converted displacement components.
    """
    height = int(height)
    if height <= 0:
        raise ValueError("height must be positive")
    panel = np.full((height, _COLORBAR_WIDTH, 3), 255, dtype=np.uint8)

    max_magnitude = float(max_magnitude)
    if not math.isfinite(max_magnitude) or max_magnitude < 0.0:
        max_magnitude = 0.0

    bar_x0, bar_x1 = 10, 30
    bar_y0, bar_y1 = 24, max(25, height - 14)
    bar_h = bar_y1 - bar_y0
    if bar_h > 0:
        if max_magnitude > 0.0:
            values = np.linspace(255, 0, bar_h, dtype=np.uint8)
        else:
            values = np.zeros(bar_h, dtype=np.uint8)
        turbo = cv2.cvtColor(
            cv2.applyColorMap(
                values.reshape(bar_h, 1), cv2.COLORMAP_TURBO
            ),
            cv2.COLOR_BGR2RGB,
        )
        panel[bar_y0:bar_y1, bar_x0:bar_x1] = turbo
        cv2.rectangle(
            panel, (bar_x0, bar_y0), (bar_x1, bar_y1), (40, 40, 40), 1
        )

        digits = 1 if max_magnitude >= 10.0 else 2
        for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
            y = int(round(bar_y1 - fraction * bar_h))
            y = min(max(y, bar_y0), bar_y1)
            cv2.line(panel, (bar_x1, y), (bar_x1 + 5, y), (30, 30, 30), 1)
            value = fraction * max_magnitude
            cv2.putText(
                panel,
                f"{value:.{digits}f}",
                (bar_x1 + 8, min(y + 4, height - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (20, 20, 20),
                1,
                cv2.LINE_AA,
            )

    cv2.putText(
        panel,
        "|d| px",
        (bar_x0, 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (20, 20, 20),
        1,
        cv2.LINE_AA,
    )
    cv2.line(panel, (0, 0), (0, height - 1), (210, 210, 210), 1)
    return panel


def render_flow_overlay(
    flow,
    image,
    mask,
    max_magnitude=None,
    target_hw=None,
    label=None,
    alpha=0.45,
    arrow_stride=None,
):
    """Overlay a displacement field on the original RGB image.

    Outside the actual edit mask the original RGB pixels are preserved exactly.
    Inside the mask a semi-transparent turbo heatmap encodes ``|flow|`` in image
    pixels; sparse white arrows with black outlines show the actual ``dx, dy``
    converted separately by source/latent width and height.  Image coordinates
    are y-down, so a positive ``dy`` points down.  A vertical colorbar labelled
    in image pixels is attached on the right.  The mask is always drawn, even
    when the field is all zeros.
    """
    image = _normalise_image(image, target_hw)
    target_h, target_w = image.shape[:2]
    mask_bool = _mask_to_target(mask, (target_h, target_w))
    dx, dy = flow_pixel_components(flow, (target_h, target_w))
    magnitude = np.hypot(dx, dy)

    if max_magnitude is None:
        inside = magnitude[mask_bool]
        max_magnitude = float(inside.max()) if inside.size else float(magnitude.max())
    max_magnitude = float(max_magnitude)
    if not math.isfinite(max_magnitude) or max_magnitude < 0.0:
        max_magnitude = 0.0
    normaliser = max_magnitude if max_magnitude > 0.0 else 1.0

    normalised = np.clip(
        magnitude / normaliser * 255.0, 0.0, 255.0
    ).astype(np.uint8)
    turbo = cv2.cvtColor(
        cv2.applyColorMap(normalised, cv2.COLORMAP_TURBO),
        cv2.COLOR_BGR2RGB,
    )
    blend = np.clip(
        (1.0 - float(alpha)) * image.astype(np.float32)
        + float(alpha) * turbo.astype(np.float32),
        0.0,
        255.0,
    ).astype(np.uint8)
    overlay = image.copy()
    overlay[mask_bool] = blend[mask_bool]

    # Sparse quiver on the latent grid, drawn at image-pixel displacement.
    flow_np = _flow_to_numpy(flow)
    latent_h, latent_w = flow_np.shape[:2]
    if arrow_stride is None:
        arrow_stride = max(1, int(round(min(latent_h, latent_w) / 6.0)))
    arrow_stride = max(1, int(arrow_stride))
    scale_x = target_w / float(latent_w)
    scale_y = target_h / float(latent_h)
    for y in range(arrow_stride // 2, latent_h, arrow_stride):
        for x in range(arrow_stride // 2, latent_w, arrow_stride):
            start_x = int(round(x * scale_x))
            start_y = int(round(y * scale_y))
            start_x = min(max(start_x, 0), target_w - 1)
            start_y = min(max(start_y, 0), target_h - 1)
            if not mask_bool[start_y, start_x]:
                continue
            vx = float(dx[start_y, start_x])
            vy = float(dy[start_y, start_x])
            if not math.isfinite(vx) or not math.isfinite(vy):
                continue
            if abs(vx) + abs(vy) <= 1e-6:
                continue
            end_x = int(round(start_x + vx))
            end_y = int(round(start_y + vy))
            if (end_x, end_y) == (start_x, start_y):
                continue
            cv2.arrowedLine(
                overlay,
                (start_x, start_y),
                (end_x, end_y),
                (0, 0, 0),
                3,
                tipLength=0.28,
                line_type=cv2.LINE_AA,
            )
            cv2.arrowedLine(
                overlay,
                (start_x, start_y),
                (end_x, end_y),
                (255, 255, 255),
                1,
                tipLength=0.28,
                line_type=cv2.LINE_AA,
            )

    panel = np.concatenate(
        [overlay, render_flow_colorbar(target_h, max_magnitude)], axis=1
    )
    if label:
        panel = _add_header(
            panel, f"{label}  (common max |d|={max_magnitude:.2f} px, y-down)"
        )
    return panel


def render_flow_preview(
    flow,
    max_magnitude=None,
    target_hw=None,
    label=None,
    arrow_gain=0.9,
):
    """Render one displacement field with a caller-supplied common scale.

    Hue encodes direction, value encodes ``|flow| / max_magnitude``. The same
    ``max_magnitude`` must be passed for all compared fields to obtain a
    common-scale preview.
    """
    flow = _flow_to_numpy(flow)
    latent_h, latent_w = flow.shape[:2]
    magnitude = np.hypot(flow[..., 0], flow[..., 1])
    if max_magnitude is None:
        max_magnitude = float(magnitude.max())
    max_magnitude = float(max_magnitude)
    if not math.isfinite(max_magnitude) or max_magnitude <= 0.0:
        max_magnitude = 1.0

    angle = np.arctan2(flow[..., 1], flow[..., 0])
    hue = ((angle + np.pi) / (2.0 * np.pi) * 179.0).astype(np.uint8)
    value = np.clip(magnitude / max_magnitude * 255.0, 0.0, 255.0).astype(np.uint8)
    hsv = np.stack(
        [hue, np.full_like(hue, 255), value], axis=-1
    )
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    if target_hw is None:
        target_h, target_w = latent_h, latent_w
    else:
        target_h, target_w = int(target_hw[0]), int(target_hw[1])
    if (target_h, target_w) != (latent_h, latent_w):
        rgb = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_NEAREST)

    # Direction arrows on a coarse grid, scaled by the same common magnitude.
    stride = max(1, min(latent_h, latent_w) // 12)
    sx = target_w / float(latent_w)
    sy = target_h / float(latent_h)
    for y in range(stride // 2, latent_h, stride):
        for x in range(stride // 2, latent_w, stride):
            dx, dy = float(flow[y, x, 0]), float(flow[y, x, 1])
            if abs(dx) + abs(dy) <= 1e-9:
                continue
            start = (int(round(x * sx)), int(round(y * sy)))
            end = (
                int(round((x + dx * arrow_gain) * sx)),
                int(round((y + dy * arrow_gain) * sy)),
            )
            if start == end:
                continue
            cv2.arrowedLine(rgb, start, end, (0, 0, 0), 3, tipLength=0.3)
            cv2.arrowedLine(rgb, start, end, (255, 255, 255), 1, tipLength=0.3)

    if label:
        text = f"{label}  (|flow| common max={max_magnitude:.2f} lat)"
        rgb = _add_header(rgb, text)
    return rgb


def _add_header(image, text):
    header = np.full((_HEADER_HEIGHT, image.shape[1], 3), 255, dtype=np.uint8)
    cv2.putText(
        header,
        text,
        (6, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (20, 20, 20),
        1,
        cv2.LINE_AA,
    )
    return np.concatenate([header, image], axis=0)


def render_image_panel(image, label=None):
    """Convert a final image to a uint8 RGB panel with an optional header."""
    image = np.asarray(image)
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.ndim == 3 and image.shape[-1] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    if label:
        image = _add_header(image, label)
    return image


def render_horizontal_mosaic(panels, separator=8):
    """Concatenate equally sized panels left-to-right with white separators."""
    if not panels:
        raise ValueError("panels must not be empty")
    height = max(p.shape[0] for p in panels)
    padded = []
    for panel in panels:
        if panel.shape[0] != height:
            pad = np.full(
                (height - panel.shape[0], panel.shape[1], 3), 255, dtype=np.uint8
            )
            panel = np.concatenate([panel, pad], axis=0)
        padded.append(panel)
    pieces = []
    for idx, panel in enumerate(padded):
        if idx:
            pieces.append(
                np.full((height, separator, 3), 255, dtype=np.uint8)
            )
        pieces.append(panel)
    return np.concatenate(pieces, axis=1)
