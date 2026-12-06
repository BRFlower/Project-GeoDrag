"""Per-case DragBench evaluation plus paired differences against a baseline.

The standard evaluator only prints aggregate means. This script keeps every
case's metrics so several partition modes can be compared on identical cases.

Example:

    DIFT_MODEL=local_pretrained_models/stable-diffusion-2-1 \
    python experiments/eval_per_case.py \
        --result_dirs outputs_exp/tune/exp_absolute,outputs_exp/tune/exp_fusion_p2,... \
        --output outputs_exp/tune/per_case.json

The first directory is the baseline.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fire  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from pytorch_lightning import seed_everything  # noqa: E402

from evaluation.eval import eval as eval_case  # noqa: E402
from evaluation.eval import prepare_eval_models  # noqa: E402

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
METRICS = ["MD", "IF", "DAI_r1", "DAI_r10", "DAI_r20"]
LOWER_IS_BETTER = {"MD": True, "IF": False, "DAI_r1": True, "DAI_r10": True, "DAI_r20": True}


def _collect(models, result_dir, device):
    result_dir = Path(result_dir)
    cases = {}
    for cat in DRAGBENCH_CATEGORY:
        cat_path = result_dir / cat
        if not cat_path.exists():
            continue
        for case in sorted(cat_path.iterdir()):
            if not case.is_dir():
                continue
            original = case / "original_image.png"
            meta = case / "meta_data.pkl"
            dragged = case / "dragged_image.png"
            if not (original.exists() and meta.exists() and dragged.exists()):
                continue
            res = eval_case(
                models,
                ["MD", "IF", "DAI"],
                str(original),
                str(meta),
                str(dragged),
                device,
            )
            cases[f"{cat}/{case.name}"] = {
                "MD": float(res["Mean MD"]),
                "IF": float(res["IF"]),
                "DAI_r1": float(res["DAI_r1"]),
                "DAI_r10": float(res["DAI_r10"]),
                "DAI_r20": float(res["DAI_r20"]),
            }
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return cases


def _paired(config, baseline):
    common = sorted(set(config) & set(baseline))
    out = {}
    for metric in METRICS:
        diffs = np.array(
            [config[c][metric] - baseline[c][metric] for c in common], dtype=np.float64
        )
        if LOWER_IS_BETTER[metric]:
            wins = int((diffs < 0).sum())
            losses = int((diffs > 0).sum())
        else:
            wins = int((diffs > 0).sum())
            losses = int((diffs < 0).sum())
        out[metric] = {
            "n": len(common),
            "mean": float(diffs.mean()) if len(diffs) else float("nan"),
            "std": float(diffs.std(ddof=1)) if len(diffs) > 1 else float("nan"),
            "wins": wins,
            "losses": losses,
        }
    return out


def run(result_dirs, output="outputs_exp/tune/per_case.json", device="cuda"):
    """Evaluate every result directory and report paired differences."""
    if isinstance(result_dirs, str):
        result_dirs = result_dirs.split(",")
    dirs = [Path(str(p).strip()) for p in result_dirs if str(p).strip()]
    if not dirs:
        raise ValueError("no result_dirs given")
    seed_everything(42)
    models = prepare_eval_models(device=device)

    per_config = {}
    for result_dir in dirs:
        print(f"Evaluating {result_dir} ...")
        per_config[result_dir.name] = _collect(models, result_dir, device)

    baseline_name = dirs[0].name
    baseline = per_config[baseline_name]
    paired = {
        name: _paired(cases, baseline)
        for name, cases in per_config.items()
        if name != baseline_name
    }

    per_category_paired = {}
    for name, cases in per_config.items():
        if name == baseline_name:
            continue
        per_category_paired[name] = {}
        for cat in DRAGBENCH_CATEGORY:
            sub_cases = {k: v for k, v in cases.items() if k.startswith(cat + "/")}
            sub_base = {k: v for k, v in baseline.items() if k.startswith(cat + "/")}
            if sub_cases and sub_base:
                per_category_paired[name][cat] = _paired(sub_cases, sub_base)

    payload = {
        "baseline": baseline_name,
        "configs": per_config,
        "paired_vs_baseline": paired,
        "per_category_paired": per_category_paired,
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote {output}")

    print(f"\nPaired differences vs `{baseline_name}` (case-matched):")
    for name, metrics in paired.items():
        print(f"\n{name}")
        for metric in METRICS:
            m = metrics[metric]
            print(
                f"  {metric}: mean {m['mean']:+.4f} ± {m['std']:.4f} "
                f"(wins {m['wins']}, losses {m['losses']}, n={m['n']})"
            )


if __name__ == "__main__":
    fire.Fire(run)
