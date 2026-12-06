"""Rank DragBench multi-handle cases by handle depth separation.

The depth gate can only help when handles sit on different depth layers. This
script mirrors the latent-resolution depth preparation used by
``displacement_field_computation`` (mask-normalized depth, bilinear sampling at
latent handle coordinates) and ranks cases by the largest pairwise handle depth
difference.

Example:

    conda activate geodrag
    python experiments/rank_depth_separation.py \
        --cfg_file_name configs/base_configs.yaml \
        --benchmark_path datasets/DragBench \
        --output experiments/depth_separation.csv \
        --top 30
"""

import csv
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import fire  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from PIL import Image  # noqa: E402

from pipelines import DepthAnythingV2  # noqa: E402
from utils.drag_utils import _sample_depth_bilinear  # noqa: E402

DRAGBENCH_CATEGORY = [
    "art_work",
    "land_scape",
    "building_city_view",
    "building_countryside_view",
    "animals",
    "human_head",
    "human_upper_body",
    "human_full_body",
    "interior_design",
    "other_objects",
]

DEPTH_CONFIGS = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
    "vitg": {"encoder": "vitg", "features": 384, "out_channels": [1536, 1536, 1536, 1536]},
}


def _load_depth_model(cfg, device):
    depth_cfg = cfg["depth_predictor"]
    model = DepthAnythingV2(**DEPTH_CONFIGS[depth_cfg["encoder"]])
    model.load_state_dict(torch.load(depth_cfg["pretrained"], map_location="cpu"))
    return model.to(device).eval()


def _latent_handle_depths(image, mask, points, depth_model, device, scale=8):
    """Return normalized depth at each handle, or None when degenerate."""
    latent_h, latent_w = image.shape[0] // scale, image.shape[1] // scale
    raw = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    depth = depth_model.infer_image(raw)
    depth = cv2.resize(depth, (latent_w, latent_h), interpolation=cv2.INTER_LINEAR)

    if mask.ndim == 3:
        mask = mask[..., 0]
    latent_mask = cv2.resize(
        mask.astype(np.float32), (latent_w, latent_h), interpolation=cv2.INTER_NEAREST
    ) > 0.5
    values = depth[latent_mask]
    if values.size == 0 or not np.isfinite(values).all():
        return None
    depth_min, depth_max = values.min(), values.max()
    if depth_max - depth_min < 1e-6:
        return None
    depth_norm = np.clip((depth - depth_min) / (depth_max - depth_min), 0.0, 1.0)

    handles = np.asarray(points[::2], dtype=np.float32) / float(scale)
    sampled = _sample_depth_bilinear(
        torch.from_numpy(depth_norm).to(device=device, dtype=torch.float32),
        torch.from_numpy(handles).to(device=device, dtype=torch.float32),
    )
    return sampled.detach().cpu().numpy(), handles


def rank(
    cfg_file_name,
    benchmark_path,
    output="experiments/depth_separation.csv",
    device="cuda",
    scale=8,
    top=30,
):
    """Rank all multi-handle cases by maximum pairwise handle depth difference."""
    cfg = OmegaConf.load(cfg_file_name)
    device = torch.device(device)
    depth_model = _load_depth_model(cfg, device)
    benchmark_path = Path(benchmark_path)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    with torch.no_grad():
        for cat in DRAGBENCH_CATEGORY:
            cat_path = benchmark_path / cat
            if not cat_path.exists():
                print(f"[skip] {cat_path} does not exist")
                continue
            for case in sorted(cat_path.iterdir()):
                if not case.is_dir():
                    continue
                meta_path = case / "meta_data.pkl"
                image_path = case / "original_image.png"
                if not meta_path.exists() or not image_path.exists():
                    continue
                with open(meta_path, "rb") as f:
                    meta = pickle.load(f)
                points = meta["points"]
                if len(points) < 4:
                    continue
                image = np.array(Image.open(image_path).convert("RGB"))
                sampled = _latent_handle_depths(
                    image, meta["mask"], points, depth_model, device, scale=scale
                )
                if sampled is None:
                    continue
                handle_depths, handles = sampled
                pair_diffs = [
                    abs(float(handle_depths[i] - handle_depths[j]))
                    for i in range(len(handle_depths))
                    for j in range(i + 1, len(handle_depths))
                ]
                rows.append(
                    {
                        "category": cat,
                        "case": case.name,
                        "n_pairs": len(handle_depths),
                        "max_depth_diff": max(pair_diffs),
                        "mean_depth_diff": float(np.mean(pair_diffs)),
                        "handle_depths": " ".join(f"{v:.4f}" for v in handle_depths),
                        "handle_xy": " ".join(
                            f"({x:.1f},{y:.1f})" for x, y in handles
                        ),
                    }
                )

    rows.sort(key=lambda r: r["max_depth_diff"], reverse=True)
    fieldnames = [
        "category",
        "case",
        "n_pairs",
        "max_depth_diff",
        "mean_depth_diff",
        "handle_depths",
        "handle_xy",
    ]
    with open(output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    candidate_txt = output.with_suffix(".txt")
    with open(candidate_txt, "w") as f:
        for row in rows[:top]:
            f.write(f"{row['category']}/{row['case']}\n")

    print(f"Wrote {len(rows)} multi-handle cases to {output}")
    print(f"Wrote top {min(top, len(rows))} candidates to {candidate_txt}")
    for row in rows[:top]:
        print(
            f"{row['max_depth_diff']:.4f}  {row['category']}/{row['case']}  "
            f"pairs={row['n_pairs']}  depths=[{row['handle_depths']}]"
        )
    return rows


if __name__ == "__main__":
    fire.Fire(rank)
