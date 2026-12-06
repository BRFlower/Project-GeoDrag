"""Build a side-by-side comparison image for one DragBench case.

Example:

    python experiments/make_comparison_grid.py \
        --case animals/JH_2023-09-14-1827-06 \
        --result_dirs absolute=outputs_exp/tune/exp_absolute,fusion_p2=outputs_exp/tune/exp_fusion_p2 \
        --output outputs_exp/comparisons/cat_fusion.png
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import fire  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

LABEL_HEIGHT = 28


def _label(image, text):
    canvas = np.full((LABEL_HEIGHT, image.shape[1], 3), 255, dtype=np.uint8)
    cv2.putText(
        canvas,
        text,
        (6, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (20, 20, 20),
        1,
        cv2.LINE_AA,
    )
    return np.concatenate([canvas, image], axis=0)


def run(case, result_dirs, output, benchmark="datasets/DragBench"):
    """Save ``original | config1 | config2 | ...`` for one case."""
    benchmark = Path(benchmark)
    category, name = case.split("/", 1)

    original = np.array(
        Image.open(benchmark / category / name / "original_image.png").convert("RGB")
    )
    panels = [("original", original)]
    if isinstance(result_dirs, str):
        result_dirs = result_dirs.split(",")
    for item in result_dirs:
        item = str(item).strip()
        if not item:
            continue
        label, path = item.split("=", 1)
        candidates = [
            Path(path) / category / name / "dragged_image.png",
            Path(path) / "dragged_image.png",
        ]
        image_path = next((p for p in candidates if p.exists()), None)
        if image_path is None:
            raise FileNotFoundError(candidates[0])
        image = np.array(Image.open(image_path).convert("RGB"))
        if image.shape[:2] != original.shape[:2]:
            image = cv2.resize(image, (original.shape[1], original.shape[0]))
        panels.append((label.strip(), image))

    separator = np.full((panels[0][1].shape[0] + LABEL_HEIGHT, 6, 3), 255, np.uint8)
    pieces = []
    for i, (label, image) in enumerate(panels):
        if i:
            pieces.append(separator)
        pieces.append(_label(image, label))
    grid = np.concatenate(pieces, axis=1)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(output)
    print(f"Wrote {output} ({grid.shape[1]}x{grid.shape[0]})")
    return str(output)


if __name__ == "__main__":
    fire.Fire(run)
