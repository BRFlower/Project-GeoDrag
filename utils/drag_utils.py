from math import tau
import cv2
import copy
import math
import warnings
import torch
import torch.nn.functional as F
import numpy as np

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

    # Compute the influence weight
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
    d_h = depth[y, x].clamp(min=1e-4)
    if mode == 'auto': # NOTE: Do not use 'auto' mode in all experiments, as it may lead to unstable results.
        alpha = estimate_alpha_from_depth(depth, mask, beta=alpha)
        print(f"Automatically estimated alpha: {alpha}")
    f = (depth / d_h) ** alpha
    f = torch.clamp(f, min=lower_scale, max=upper_scale)
    f[mask == 0] = 0.0
    return f

# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = #
# = = = = = = = = Partition mode helpers = = = = = = = = = = = = #
# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = #

_PARTITION_MODES = ("absolute", "full_mask_hard", "fusion")
_FUSION_DEPTH_MODES = ("none", "similarity")
_FUSION_DEPTH_NORMS = ("mask", "image")


def _require_finite_non_negative(name, value):
    """Validate that ``value`` is a finite non-negative scalar."""
    try:
        value_f = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
    if not math.isfinite(value_f) or value_f < 0.0:
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")


def _validate_partition_options(
    partition_mode,
    fusion_power,
    fusion_eps,
    fusion_anchor_radius,
    fusion_depth_mode,
    fusion_depth_lambda,
    fusion_depth_norm,
):
    """Validate the user-facing partition / fusion options."""
    if partition_mode not in _PARTITION_MODES:
        raise ValueError(
            f"partition_mode must be one of {_PARTITION_MODES}, got {partition_mode!r}"
        )
    _require_finite_non_negative("fusion_power", fusion_power)
    try:
        fusion_eps_f = float(fusion_eps)
    except (TypeError, ValueError):
        raise ValueError(f"fusion_eps must be a finite number > 0, got {fusion_eps!r}")
    if not math.isfinite(fusion_eps_f) or fusion_eps_f <= 0.0:
        raise ValueError(f"fusion_eps must be a finite number > 0, got {fusion_eps!r}")
    _require_finite_non_negative("fusion_anchor_radius", fusion_anchor_radius)
    if fusion_depth_mode not in _FUSION_DEPTH_MODES:
        raise ValueError(
            f"fusion_depth_mode must be one of {_FUSION_DEPTH_MODES}, "
            f"got {fusion_depth_mode!r}"
        )
    _require_finite_non_negative("fusion_depth_lambda", fusion_depth_lambda)
    if fusion_depth_norm not in _FUSION_DEPTH_NORMS:
        raise ValueError(
            f"fusion_depth_norm must be one of {_FUSION_DEPTH_NORMS}, "
            f"got {fusion_depth_norm!r}"
        )


def _validate_handle_points(handle_points, target_points, latent_H, latent_W):
    """Check point shapes, finite values and latent-grid bounds.

    Handles outside the mask are allowed; handles outside the latent grid are
    not, because the depth field is sampled at the handle location.
    """
    if handle_points.ndim != 2 or handle_points.shape[-1] != 2:
        raise ValueError(
            f"handle_points must have shape [N, 2], got {tuple(handle_points.shape)}"
        )
    if target_points.ndim != 2 or target_points.shape != handle_points.shape:
        raise ValueError(
            "target_points must have the same shape [N, 2] as handle_points, "
            f"got {tuple(target_points.shape)} vs {tuple(handle_points.shape)}"
        )
    if not torch.isfinite(handle_points).all().item():
        raise ValueError("handle_points contains non-finite values")
    if not torch.isfinite(target_points).all().item():
        raise ValueError("target_points contains non-finite values")
    if handle_points.shape[0] == 0:
        return
    xs = handle_points[:, 0]
    ys = handle_points[:, 1]
    x_min, x_max = xs.min().item(), xs.max().item()
    y_min, y_max = ys.min().item(), ys.max().item()
    if x_min < 0.0 or x_max > latent_W - 1 or y_min < 0.0 or y_max > latent_H - 1:
        raise ValueError(
            "handle_points must lie inside the latent grid "
            f"x in [0, {latent_W - 1}], y in [0, {latent_H - 1}]; got "
            f"x in [{x_min:.2f}, {x_max:.2f}], y in [{y_min:.2f}, {y_max:.2f}]"
        )


def _sample_depth_bilinear(depth_map, coords_xy):
    """Bilinearly sample ``depth_map`` at float (x, y) latent coordinates.

    Args:
        depth_map (Float[Tensor, 'H W']): Latent-resolution depth map.
        coords_xy (Float[Tensor, 'N 2']): Coordinates in latent cells, x first.

    Returns:
        Float[Tensor, 'N']: Sampled depth values.
    """
    latent_H, latent_W = depth_map.shape
    coords_xy = coords_xy.float()
    if latent_H == 1 and latent_W == 1:
        return depth_map.reshape(1).expand(coords_xy.shape[0])

    if latent_W > 1:
        grid_x = coords_xy[:, 0] * (2.0 / (latent_W - 1)) - 1.0
    else:
        grid_x = torch.zeros_like(coords_xy[:, 0])
    if latent_H > 1:
        grid_y = coords_xy[:, 1] * (2.0 / (latent_H - 1)) - 1.0
    else:
        grid_y = torch.zeros_like(coords_xy[:, 1])

    grid = torch.stack([grid_x, grid_y], dim=-1).view(1, -1, 1, 2)
    sampled = F.grid_sample(
        depth_map.view(1, 1, latent_H, latent_W).float(),
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return sampled.view(-1)


def _prepare_depth_logits(
    depth_map,
    mask,
    handle_points,
    fusion_depth_mode,
    fusion_depth_lambda,
    fusion_depth_norm,
):
    """Build the depth-similarity term of the fusion logits.

    Returns:
        tuple[Tensor | None, str | None]: ``(logits [N, H, W], disable_reason)``.
        ``logits`` is None when the depth term is disabled.
    """
    if fusion_depth_mode == "none" or float(fusion_depth_lambda) == 0.0:
        return None, None
    if not torch.isfinite(depth_map).all().item():
        return None, "non-finite depth map"

    if fusion_depth_norm == "mask":
        values = depth_map[mask]
    else:
        values = depth_map.reshape(-1)
    if values.numel() == 0:
        return None, "empty depth region"

    depth_min = values.min()
    depth_max = values.max()
    if not torch.isfinite(depth_min).item() or not torch.isfinite(depth_max).item():
        return None, "non-finite depth statistics"
    depth_span = (depth_max - depth_min).item()
    if depth_span < 1e-6:
        return None, "degenerate depth range"

    depth_norm = (
        ((depth_map - depth_min) / (depth_max - depth_min)).clamp(0.0, 1.0).float()
    )
    handle_depth = _sample_depth_bilinear(depth_norm, handle_points)
    if not torch.isfinite(handle_depth).all().item():
        return None, "non-finite handle depth"

    logits = -float(fusion_depth_lambda) * (
        depth_norm.unsqueeze(0) - handle_depth[:, None, None]
    ).abs()
    return logits, None


def _compute_full_mask_fields(
    handle_points,
    target_points,
    full_mask,
    depth_map,
    pixel_grid,
    latent_H,
    latent_W,
    O,
    R,
    gamma_ratio,
    upper_scale,
    lower_scale,
    alpha,
    beta,
    scale,
    device,
):
    """Compute every handle's displacement field over the full mask.

    This is the shared field set used by both ``full_mask_hard`` and ``fusion``;
    the two modes differ only in how the fields are weighted.

    Returns:
        Float[Tensor, 'N H W 2']: Per-handle displacement fields.
    """
    fields = []
    for i in range(handle_points.shape[0]):
        handle = handle_points[i]
        target = target_points[i]
        direction = target - handle
        if direction.norm() < 1e-4:
            fields.append(torch.zeros(latent_H, latent_W, 2, device=device))
            continue

        gamma = gamma_ratio * 2 * R
        pixel_distance = torch.norm(pixel_grid - handle[None, None, :], dim=-1)
        DF_weight_plane = plane_aware_influence_fun(
            handle,
            full_mask,
            latent_H,
            latent_W,
            O,
            R,
            beta,
            device,
            mode="linear",
        )
        DF_weight_depth = geometry_aware_influence_fun(
            depth_map,
            full_mask,
            handle,
            upper_scale,
            lower_scale,
            alpha=alpha,
            mode="linear",
        )
        lambda_fusion = pixel_distance / (pixel_distance + gamma + 1e-6)
        DF_weight_fusion = (
            (1 - lambda_fusion) * DF_weight_plane
            + lambda_fusion * DF_weight_depth
        )
        fields.append(
            DF_weight_fusion.unsqueeze(-1) * direction.view(1, 1, 2) * scale
        )
    return torch.stack(fields, dim=0)


def _handle_displacement_residuals(flow, handle_points, target_points, latent_H, latent_W):
    """Report ``flow(handle) - (target - handle)`` for every handle."""
    residuals = []
    for i in range(handle_points.shape[0]):
        x = int(round(float(handle_points[i, 0].item())))
        y = int(round(float(handle_points[i, 1].item())))
        x = min(max(x, 0), latent_W - 1)
        y = min(max(y, 0), latent_H - 1)
        residual = flow[y, x] - (target_points[i] - handle_points[i])
        residuals.append([float(v) for v in residual.detach().float().cpu()])
    return residuals


def _empty_diagnostics(partition_mode):
    """Diagnostics payload used when the mask / handle list is empty."""
    return {
        "partition_mode": partition_mode,
        "weights": None,
        "fields": None,
        "handle_residuals": [],
        "inactive_handles": [],
        "zero_field_pixels": 0,
        "cancellation_pixels": 0,
        "depth_term_disabled": False,
        "depth_term_disable_reason": None,
        "anchor_overlap_pixels": 0,
        "anchor_conflicting_target_pixels": 0,
        "coincident_conflicting_handles": [],
    }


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
    depth_weight=4.0,
    partition_mode="absolute",
    fusion_power=2.0,
    fusion_eps=1e-3,
    fusion_anchor_radius=0.0,
    fusion_depth_mode="none",
    fusion_depth_lambda=0.0,
    fusion_depth_norm="mask",
    return_diagnostics=False,
    **kwargs
):
    """Compute the displacement field based on user-defined point drags.

    Args:
        depth_predictor: The depth prediction model. In our experiments, we use Depth Anything V2.
        source_image (Float[np.ndarray, 'H W C']): The source image in numpy array format.
        mask (Bool[torch.Tensor, '1 1 H W']): The mask indicating the region of interest.
        handle_points (Float[torch.Tensor, 'N 2']): List of handle points.
        target_points (Float[torch.Tensor, 'N 2']): List of target points.
        gamma_ratio (float): The gamma ratio for displacement field computation. Defaults to 0.5.
        upper_scale (float): The upper scale for geometry-aware influence function. Defaults to 5.
        lower_scale (float): The lower scale for geometry-aware influence function. Defaults to 1e-5.
        alpha (float): The alpha parameter for geometry-aware influence function. Defaults to 1.0.
        beta (float): The beta parameter for plane-aware influence function. Defaults to 1.0.
        scale (float): The overall scale for the displacement field. Defaults to 1.0.
        depth_weight (float): Penalty (relative to a unit step) for crossing a unit of
            normalized depth change when partitioning the mask between multiple handles.
            Defaults to 4.0; 0 falls back to a plain mask-only partition.
        partition_mode (str): Multi-handle aggregation mode.
            - ``"absolute"``: the paper's conflict-free hard partition (default).
            - ``"full_mask_hard"``: compute every handle's field over the full mask,
              then assign each pixel to the nearest handle with one-hot weights.
            - ``"fusion"``: compute every handle's field over the full mask, then
              blend the displacement vectors with distance (and optional depth)
              weights. Single-handle inputs reuse the absolute path in all modes.
        fusion_power (float): Inverse-distance exponent ``p`` for ``fusion``. Defaults to 2.0.
        fusion_eps (float): Positive stabilizer added before ``log``. Defaults to 1e-3.
        fusion_anchor_radius (float): Radius (latent cells) in which fusion weights are
            replaced by a one-hot assignment to the nearest handle. 0 disables it.
        fusion_depth_mode (str): ``"none"`` (default) or ``"similarity"``. Similarity
            multiplies the spatial weight by ``exp(-lambda * |D(x) - D(h_i)|)``.
        fusion_depth_lambda (float): Depth-similarity strength for ``fusion``. 0 disables.
        fusion_depth_norm (str): ``"mask"`` (default) or ``"image"``; range used to
            normalize depth before building the similarity term.
        return_diagnostics (bool): When True, also return a diagnostics dict with the
            per-handle fusion weights, handle residuals and degeneracy counters.

    Returns:
        Float[torch.Tensor, 'H W 2']: The computed displacement field. When
        ``return_diagnostics`` is True, returns ``(flow, diagnostics)``.
    """
    device = mask.device
    _validate_partition_options(
        partition_mode,
        fusion_power,
        fusion_eps,
        fusion_anchor_radius,
        fusion_depth_mode,
        fusion_depth_lambda,
        fusion_depth_norm,
    )
    _require_finite_non_negative("depth_weight", depth_weight)

    # depth prediction
    if source_image.ndim == 2:
        raw_img = cv2.cvtColor(source_image, cv2.COLOR_GRAY2BGR)
    elif source_image.shape[-1] == 4:
        raw_img = cv2.cvtColor(source_image, cv2.COLOR_RGBA2BGR)
    else:
        raw_img = cv2.cvtColor(source_image, cv2.COLOR_RGB2BGR)
    depth_map = depth_predictor.infer_image(raw_img) # HxW raw depth map in numpy
    latent_H, latent_W = mask.shape[-2:]
    depth_map  = cv2.resize(depth_map , (latent_W, latent_H), interpolation=cv2.INTER_LINEAR)
    depth_map = torch.from_numpy(depth_map).to(device) # HxW
    depth_range = (depth_map.max() - depth_map.min()).clamp_min(1e-6)
    depth_map = (depth_map - depth_map.min()) / depth_range

    # conflict-free partition
    N = handle_points.shape[0]
    flow = torch.zeros(latent_H, latent_W, 2, device=device)
    yy, xx = torch.meshgrid(torch.arange(latent_H, device=device), torch.arange(latent_W, device=device), indexing='ij')
    pixel_grid = torch.stack([xx, yy], dim=-1).float()  # [H, W, 2]
    mask = mask.squeeze(0).squeeze(0).bool()
    _validate_handle_points(handle_points, target_points, latent_H, latent_W)

    masked_coords = mask.nonzero(as_tuple=False)  # [M, 2] -> (y, x)
    if N == 0 or masked_coords.numel() == 0:
        if return_diagnostics:
            return flow, _empty_diagnostics(partition_mode)
        return flow

    coords_xy = masked_coords[:, [1, 0]].float()  # [M, 2] (x, y)
    distances = torch.norm(coords_xy[:, None, :] - handle_points[None, :, :], dim=-1)
    assignments = distances.argmin(dim=-1)

    if N > 1 and float(depth_weight) > 0.0:
        from heapq import heappop, heappush

        # Multi-source Dijkstra over the editable mask: moving into a neighbouring
        # cell costs 1 + depth_weight * |delta depth|, so the border between two
        # handles follows depth discontinuities rather than a straight midline.
        depth_values = np.nan_to_num(
            depth_map.detach().float().cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0
        )
        editable = mask.cpu().numpy().astype(bool)
        coords = masked_coords.cpu().numpy()
        # Snap each handle to the closest editable cell.
        seeds = coords[distances.argmin(dim=0).cpu().numpy()]

        path_cost = np.full(editable.shape, np.inf, dtype=np.float64)
        owners = np.full(editable.shape, -1, dtype=np.int64)
        queue = []
        for handle_id, (y, x) in enumerate(seeds.tolist()):
            if not editable[y, x] or owners[y, x] != -1:
                continue
            path_cost[y, x] = 0.0
            owners[y, x] = handle_id
            heappush(queue, (0.0, handle_id, y, x))

        neighbors = ((-1, 0), (1, 0), (0, -1), (0, 1))
        while queue:
            cost, handle_id, y, x = heappop(queue)
            if handle_id != owners[y, x] or cost > path_cost[y, x]:
                continue  # stale heap entry
            for dy, dx in neighbors:
                ny, nx = y + dy, x + dx
                if not (0 <= ny < latent_H and 0 <= nx < latent_W) or not editable[ny, nx]:
                    continue
                step = 1.0 + depth_weight * abs(
                    float(depth_values[ny, nx]) - float(depth_values[y, x])
                )
                next_cost = cost + step
                if next_cost < path_cost[ny, nx]:
                    path_cost[ny, nx] = next_cost
                    owners[ny, nx] = handle_id
                    heappush(queue, (next_cost, handle_id, ny, nx))

        path_assignments = torch.from_numpy(owners[coords[:, 0], coords[:, 1]]).to(device)
        # Components without a seed retain their original Euclidean assignment.
        assignments = torch.where(path_assignments >= 0, path_assignments, assignments)

    # ------------------------------------------------------------------ #
    # full_mask_hard / fusion: every handle gets a field over the full mask
    # ------------------------------------------------------------------ #
    if partition_mode != "absolute" and N > 1:
        handle_points_f = handle_points.float()
        target_points_f = target_points.float()

        full_mask = mask
        O_full, R_full = get_circle(mask=full_mask.unsqueeze(0).unsqueeze(0))
        fields = _compute_full_mask_fields(
            handle_points_f,
            target_points_f,
            full_mask,
            depth_map,
            pixel_grid,
            latent_H,
            latent_W,
            O_full,
            R_full,
            gamma_ratio,
            upper_scale,
            lower_scale,
            alpha,
            beta,
            scale,
            device,
        ).to(dtype=flow.dtype)  # [N, H, W, 2]

        directions = target_points_f - handle_points_f
        direction_norms = directions.norm(dim=-1)
        active = direction_norms >= 1e-4
        inactive_handles = [i for i in range(N) if not bool(active[i].item())]
        dist_to_handles = torch.norm(
            pixel_grid[None, :, :, :] - handle_points_f[:, None, None, :], dim=-1
        )  # [N, H, W]

        depth_logits = None
        depth_disable_reason = None
        anchor_overlap = 0
        anchor_conflicts = 0

        if partition_mode == "fusion":
            depth_logits, depth_disable_reason = _prepare_depth_logits(
                depth_map,
                mask,
                handle_points_f,
                fusion_depth_mode,
                fusion_depth_lambda,
                fusion_depth_norm,
            )
            if (
                fusion_depth_mode == "similarity"
                and float(fusion_depth_lambda) > 0.0
                and depth_logits is None
            ):
                warnings.warn(
                    f"[partition] depth term disabled: {depth_disable_reason}"
                )

            logits = -float(fusion_power) * torch.log(
                dist_to_handles + float(fusion_eps)
            )
            if depth_logits is not None:
                logits = logits + depth_logits
            if not bool(active.all().item()):
                logits = logits.clone()
                logits[~active] = torch.finfo(logits.dtype).min
            if bool(active.any().item()):
                weights = torch.softmax(logits, dim=0)
            else:
                weights = torch.zeros(
                    N, latent_H, latent_W, device=device, dtype=flow.dtype
                )

            if float(fusion_anchor_radius) > 0.0 and bool(active.any().item()):
                near = (dist_to_handles <= float(fusion_anchor_radius)) & active[
                    :, None, None
                ]
                anchor_overlap = int(
                    (mask & (near.sum(dim=0) >= 2)).sum().item()
                )
                distance_for_anchor = dist_to_handles.clone()
                distance_for_anchor[~active] = torch.finfo(
                    distance_for_anchor.dtype
                ).max
                nearest = distance_for_anchor.argmin(dim=0)
                nearest_distance = distance_for_anchor.min(dim=0).values
                anchor = (nearest_distance <= float(fusion_anchor_radius)) & mask
                one_hot = F.one_hot(nearest, num_classes=N).permute(2, 0, 1).to(
                    weights.dtype
                )
                weights = torch.where(anchor.unsqueeze(0), one_hot, weights)

                if anchor_overlap > 0:
                    conflict_map = torch.zeros_like(mask)
                    for i in range(N):
                        for j in range(i + 1, N):
                            if bool(active[i].item()) and bool(active[j].item()):
                                if (directions[i] - directions[j]).norm() > 1e-6:
                                    conflict_map |= near[i] & near[j] & mask
                    anchor_conflicts = int(conflict_map.sum().item())
        else:  # full_mask_hard
            distance_for_assign = dist_to_handles.clone()
            distance_for_assign[~active] = torch.finfo(
                distance_for_assign.dtype
            ).max
            nearest = distance_for_assign.argmin(dim=0)
            weights = F.one_hot(nearest, num_classes=N).permute(2, 0, 1).to(
                dtype=flow.dtype
            )

        weights = weights * mask.unsqueeze(0)
        flow = (weights.unsqueeze(-1) * fields).sum(dim=0)
        flow = flow * mask.unsqueeze(-1)

        field_present = (fields.norm(dim=-1) > 0).any(dim=0)
        zero_field_pixels = int((mask & ~field_present).sum().item())
        weighted_magnitude = (weights * fields.norm(dim=-1)).sum(dim=0)
        flow_magnitude = flow.norm(dim=-1)
        cancellation = (
            mask
            & (weighted_magnitude > 1e-8)
            & (flow_magnitude <= 1e-6 * weighted_magnitude)
        )
        cancellation_pixels = int(cancellation.sum().item())

        coincident_conflicts = []
        for i in range(N):
            for j in range(i + 1, N):
                if (handle_points_f[i] - handle_points_f[j]).norm().item() <= 1e-6:
                    if (directions[i] - directions[j]).norm().item() > 1e-6:
                        coincident_conflicts.append([i, j])
        if coincident_conflicts:
            warnings.warn(
                "[partition] coincident handles with different targets: "
                f"{coincident_conflicts}"
            )

        diagnostics = {
            "partition_mode": partition_mode,
            "weights": weights.detach().float().cpu(),
            "fields": fields.detach().float().cpu(),
            "handle_residuals": _handle_displacement_residuals(
                flow.detach(), handle_points_f, target_points_f, latent_H, latent_W
            ),
            "inactive_handles": inactive_handles,
            "zero_field_pixels": zero_field_pixels,
            "cancellation_pixels": cancellation_pixels,
            "depth_term_disabled": (
                fusion_depth_mode == "similarity"
                and float(fusion_depth_lambda) > 0.0
                and depth_logits is None
            ),
            "depth_term_disable_reason": depth_disable_reason,
            "anchor_overlap_pixels": anchor_overlap,
            "anchor_conflicting_target_pixels": anchor_conflicts,
            "coincident_conflicting_handles": coincident_conflicts,
        }
        if return_diagnostics:
            return flow, diagnostics
        return flow

    handle_points = handle_points.float()
    target_points = target_points.float()
    for i in range(N):
        sub_mask = torch.zeros(latent_H, latent_W, dtype=torch.bool, device=device)
        indices_i = masked_coords[assignments == i]
        if indices_i.numel() == 0:
            continue
        sub_mask[indices_i[:, 0], indices_i[:, 1]] = True
        
        handle = handle_points[i] 
        target = target_points[i]
        O, R = get_circle(mask=sub_mask.unsqueeze(0).unsqueeze(0))
        gamma = gamma_ratio * 2 * R
        
        direction = target - handle
        if direction.norm() < 1e-4:
            continue
        pixel_distance_from_handle = torch.norm(pixel_grid - handle[None, None, :], dim=-1)
        
        DF_weight_plane = plane_aware_influence_fun(
            handle, 
            sub_mask, 
            latent_H, 
            latent_W, 
            O, 
            R, 
            beta, 
            device, 
            mode='linear')  # [N, H, W]
        
        DF_weight_depth = geometry_aware_influence_fun(
            depth_map, 
            sub_mask, 
            handle, 
            upper_scale, 
            lower_scale, 
            alpha=alpha,
            mode='linear')  # [N, H, W]
        
        lambda_fusion = pixel_distance_from_handle / (pixel_distance_from_handle + gamma + 1e-6)  # [N, H, W]
        DF_weight_fusion = (1 - lambda_fusion) * DF_weight_plane + lambda_fusion * DF_weight_depth  # [N, H, W]
        
        direction = direction.view(1, 1, 2) 
        
        move_vector = DF_weight_fusion.unsqueeze(-1) * direction * scale
        
        flow[sub_mask] = move_vector[sub_mask]

    if not return_diagnostics:
        return flow

    # Absolute mode: expose the hard assignment as one-hot weights for
    # comparison with full_mask_hard / fusion.
    weights = torch.zeros(N, latent_H, latent_W, device=device, dtype=flow.dtype)
    weights[assignments, masked_coords[:, 0], masked_coords[:, 1]] = 1.0
    directions = target_points - handle_points
    inactive_handles = [
        i for i in range(N) if directions[i].norm() < 1e-4
    ]
    coincident_conflicts = []
    for i in range(N):
        for j in range(i + 1, N):
            if (handle_points[i] - handle_points[j]).norm().item() <= 1e-6:
                if (directions[i] - directions[j]).norm().item() > 1e-6:
                    coincident_conflicts.append([i, j])
    if coincident_conflicts:
        warnings.warn(
            "[partition] coincident handles with different targets: "
            f"{coincident_conflicts}"
        )
    diagnostics = {
        "partition_mode": partition_mode,
        "weights": weights.detach().float().cpu(),
        "fields": None,
        "handle_residuals": _handle_displacement_residuals(
            flow.detach(), handle_points, target_points, latent_H, latent_W
        ),
        "inactive_handles": inactive_handles,
        "zero_field_pixels": 0,
        "cancellation_pixels": 0,
        "depth_term_disabled": False,
        "depth_term_disable_reason": None,
        "anchor_overlap_pixels": 0,
        "anchor_conflicting_target_pixels": 0,
        "coincident_conflicting_handles": coincident_conflicts,
    }
    return flow, diagnostics

# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = #
# = = = = = = = = = = Displacement Field Render = = = = = = = = #
# = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = = #

def render_displacement_field(
    flow,
    image,
    stride=None,
    arrow_threshold=0.1,
    alpha=0.65,
    dpi=150,
):
    """Render a latent-resolution displacement field on top of its source image.

    The scalar "motion distance" is ``|flow|`` converted from latent cells to
    image pixels. It is painted as a heatmap (only where something moves) with
    direction arrows sampled on a coarse grid, plus a colorbar in pixel units.

    Args:
        flow (np.ndarray | torch.Tensor): ``(h, w, 2)`` displacement in latent
            cells; channel 0 is dx, channel 1 is dy.
        image (np.ndarray): ``(H, W)`` / ``(H, W, 3)`` / ``(H, W, 4)`` source image.
        stride (int, optional): Arrow sampling stride in latent cells. Defaults to
            None, which picks a stride giving roughly 24 arrows per side.
        arrow_threshold (float): Arrows shorter than this (image pixels) are
            dropped; the heatmap is also left untouched there.
        alpha (float): Heatmap opacity over the source image.
        dpi (int): Output resolution of the rendered figure.

    Returns:
        np.ndarray: ``(H', W', 3)`` uint8 RGB visualization.
    """
    import matplotlib
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    if isinstance(flow, torch.Tensor):
        flow = flow.detach().float().cpu().numpy()
    flow = np.asarray(flow, dtype=np.float32)
    if flow.ndim != 3 or flow.shape[-1] != 2:
        raise ValueError(f"flow must have shape (h, w, 2), got {flow.shape}")
    latent_h, latent_w = flow.shape[:2]

    img = np.asarray(image)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.ndim == 3 and img.shape[-1] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
    image_h, image_w = img.shape[:2]

    # latent cells -> image pixels
    sx, sy = image_w / latent_w, image_h / latent_h
    dx = flow[..., 0] * sx
    dy = flow[..., 1] * sy
    magnitude = np.nan_to_num(np.hypot(dx, dy), nan=0.0, posinf=0.0, neginf=0.0)
    vmax = float(magnitude.max())
    if not np.isfinite(vmax) or vmax <= 0.0:
        vmax = 1.0

    cmap = matplotlib.colormaps["turbo"]
    norm = Normalize(vmin=0.0, vmax=vmax)

    # Heatmap of the motion magnitude, resampled back to image resolution.
    mag_img = cv2.resize(magnitude, (image_w, image_h), interpolation=cv2.INTER_LINEAR)
    heat = (cmap(norm(mag_img))[..., :3] * 255.0).astype(np.float32)
    weight = np.where(mag_img > arrow_threshold, alpha, 0.0)[..., None].astype(np.float32)
    overlay = (img.astype(np.float32) * (1.0 - weight) + heat * weight)
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    fig = Figure(figsize=(6.0, 6.0 * image_h / image_w), dpi=dpi)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.imshow(overlay)
    ax.set_xlim(-0.5, image_w - 0.5)
    ax.set_ylim(image_h - 0.5, -0.5)
    ax.set_axis_off()

    # Direction arrows on a coarse latent grid (true lengths in image pixels).
    if stride is None:
        stride = max(1, int(round(max(latent_h, latent_w) / 24)))
    gy, gx = np.mgrid[0:latent_h:stride, 0:latent_w:stride]
    adx, ady = dx[gy, gx], dy[gy, gx]
    active = np.hypot(adx, ady) > arrow_threshold
    if active.any():
        ax.quiver(
            ((gx + 0.5) * sx - 0.5)[active],
            ((gy + 0.5) * sy - 0.5)[active],
            adx[active], ady[active],
            angles="xy", scale_units="xy", scale=1.0,
            color="white", edgecolor="black", linewidth=0.3, width=0.004,
        )

    mappable = ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array([])
    cbar = fig.colorbar(mappable, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label("Displacement (image pixels)", fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    fig.tight_layout(pad=0.4)

    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()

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
    return_flow_vis=False,
    depth_weight=4.0,
    partition_mode='absolute',
    fusion_power=2.0,
    fusion_eps=1e-3,
    fusion_anchor_radius=0.0,
    fusion_depth_mode='none',
    fusion_depth_lambda=0.0,
    fusion_depth_norm='mask',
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
        return_flow_vis (bool): Also return a rendered visualization of the displacement
            field (image-space motion magnitude heatmap + direction arrows). Defaults to False.
        depth_weight (float): Depth penalty for the absolute partition's Dijkstra
            weighting. Defaults to 4.0 (existing behaviour); use 0.0 for the paper's
            plain Euclidean partition.
        partition_mode (str): ``"absolute"``, ``"full_mask_hard"`` or ``"fusion"``.
        fusion_power (float): Inverse-distance exponent for ``fusion``.
        fusion_eps (float): Positive stabilizer for the fusion log-distance.
        fusion_anchor_radius (float): One-hot radius around handles for ``fusion``.
        fusion_depth_mode (str): ``"none"`` or ``"similarity"`` depth gate.
        fusion_depth_lambda (float): Strength of the depth-similarity gate.
        fusion_depth_norm (str): Depth normalization range, ``"mask"`` or ``"image"``.

    Returns:
        Float[torch.Tensor, '1 C H W']: The updated latent code after relocation.
        Bool[torch.Tensor, '1 C H W']: The interpolation mask indicating which positions were interpolated.
        np.ndarray | None: The rendered motion-field visualization when
            ``return_flow_vis`` is True, otherwise None.

    """
    
    # displacement field computation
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
        scale=scale,
        depth_weight=depth_weight,
        partition_mode=partition_mode,
        fusion_power=fusion_power,
        fusion_eps=fusion_eps,
        fusion_anchor_radius=fusion_anchor_radius,
        fusion_depth_mode=fusion_depth_mode,
        fusion_depth_lambda=fusion_depth_lambda,
        fusion_depth_norm=fusion_depth_norm,
    )

    # Optional visualization of the pixel-space motion field (for the web UI).
    flow_vis = None
    if return_flow_vis:
        try:
            flow_vis = render_displacement_field(DF, original_img_np)
        except Exception:
            import traceback
            traceback.print_exc()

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

    return invert_code_d, interpolation_mask, flow_vis

def run_drag(
    diffusion_model,
    depth_predictor,
    model_input,
    configs,
    lora_path,
    *,
    device=torch.device('cuda'),
    dtype=torch.float16,
    return_flow_vis=False,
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
            - 'depth_weight' (float): Absolute-partition depth penalty. Defaults to 4.0.
            - 'partition_mode' (str): 'absolute' | 'full_mask_hard' | 'fusion'.
            - 'fusion_power' / 'fusion_eps' (float): Fusion distance weights.
            - 'fusion_anchor_radius' (float): One-hot radius around fusion handles.
            - 'fusion_depth_mode' / 'fusion_depth_lambda' / 'fusion_depth_norm':
              optional depth-similarity gate for fusion.
        lora_path (str): The path to the LoRA weights. If None, no LoRA is applied.
        device (torch.device, optional): The device to use. Defaults to torch.device('cuda').
        dtype (torch.dtype, optional): The data type to use. Defaults to torch.float16.
        return_flow_vis (bool, optional): Also return the rendered motion-field image.
            Defaults to False.

    Returns:
        Float[torch.Tensor, '1 C H W']: The generated image tensor after drag operation.
        np.ndarray: Only when ``return_flow_vis`` is True, the RGB motion-field
            visualization (image-space displacement magnitude + arrows).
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
    updated_code, interpolation_mask, flow_vis = latent_relocation(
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
        return_flow_vis = return_flow_vis,
        depth_weight = configs.get('depth_weight', 4.0),
        partition_mode = configs.get('partition_mode', 'absolute'),
        fusion_power = configs.get('fusion_power', 2.0),
        fusion_eps = configs.get('fusion_eps', 1e-3),
        fusion_anchor_radius = configs.get('fusion_anchor_radius', 0.0),
        fusion_depth_mode = configs.get('fusion_depth_mode', 'none'),
        fusion_depth_lambda = configs.get('fusion_depth_lambda', 0.0),
        fusion_depth_norm = configs.get('fusion_depth_norm', 'mask'),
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

    if return_flow_vis:
        return gen_image, flow_vis
    return gen_image
    