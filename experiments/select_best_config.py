"""Apply the pre-registered selection rule to per-case tuning results.

Rule (fixed before looking at the results):
  1. IF must not drop by more than 0.005 vs the baseline;
  2. among qualifying configs, take the lowest MD;
  3. if MD is within 0.05, compare DAI_r1, then r10, then r20;
  4. still tied -> prefer the simpler config (spatial fusion over depth gate).

Example:

    python experiments/select_best_config.py \
        --per_case_json outputs_exp/tune/per_case.json \
        --baseline exp_absolute \
        --output reports/tuning_selection.md
"""

import argparse
import json
from pathlib import Path

METRICS = ["MD", "IF", "DAI_r1", "DAI_r10", "DAI_r20"]
IF_TOLERANCE = 0.005
MD_TOLERANCE = 0.05


def _means(cases, common):
    return {
        metric: sum(cases[c][metric] for c in common) / len(common)
        for metric in METRICS
    }


def _simplicity(name):
    """Lower is simpler: absolute < full_mask_hard < fusion spatial < fusion+depth."""
    if name == "exp_absolute":
        return 0
    if name == "exp_full_mask_hard":
        return 1
    if name.startswith("exp_fusion_p"):
        return 2
    if name.startswith("exp_fusion_depth"):
        return 3
    return 4


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per_case_json", default="outputs_exp/tune/per_case.json")
    parser.add_argument("--baseline", default="exp_absolute")
    parser.add_argument("--output", default="reports/tuning_selection.md")
    args = parser.parse_args()

    payload = json.loads(Path(args.per_case_json).read_text())
    configs = payload["configs"]
    if args.baseline not in configs:
        raise SystemExit(f"baseline {args.baseline} not found in {args.per_case_json}")

    baseline = configs[args.baseline]
    common = sorted(baseline)
    rows = []
    for name, cases in sorted(configs.items()):
        shared = sorted(set(cases) & set(common))
        means = _means(cases, shared)
        rows.append((name, means, len(shared)))

    baseline_if = next(r[1]["IF"] for r in rows if r[0] == args.baseline)
    qualified = [
        r for r in rows if r[1]["IF"] >= baseline_if - IF_TOLERANCE
    ]
    if not qualified:
        raise SystemExit("no config satisfies the IF tolerance")

    min_md = min(r[1]["MD"] for r in qualified)
    near_best = [r for r in qualified if r[1]["MD"] <= min_md + MD_TOLERANCE]
    best = sorted(
        near_best,
        key=lambda r: (
            r[1]["DAI_r1"],
            r[1]["DAI_r10"],
            r[1]["DAI_r20"],
            _simplicity(r[0]),
        ),
    )[0]

    lines = [
        "| Config | MD ↓ | IF ↑ | DAI_r1 ↓ | DAI_r10 ↓ | DAI_r20 ↓ | n | 备注 |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, means, n in rows:
        note = []
        if name == args.baseline:
            note.append("baseline")
        if name == best[0]:
            note.append("**selected**")
        lines.append(
            f"| `{name}` | "
            + " | ".join(f"{means[m]:.4f}" for m in METRICS)
            + f" | {n} | {' / '.join(note)} |"
        )

    per_category = payload.get("per_category_paired", {}).get(best[0], {})
    if per_category:
        lines += [
            "",
            f"### `{best[0]}` 分类别配对差值（vs `{args.baseline}`）",
            "",
            "| Category | MD Δ | IF Δ | DAI_r1 Δ | n |",
            "|---|---:|---:|---:|---:|",
        ]
        for cat, metrics in per_category.items():
            lines.append(
                f"| {cat} | {metrics['MD']['mean']:+.4f} | "
                f"{metrics['IF']['mean']:+.4f} | "
                f"{metrics['DAI_r1']['mean']:+.4f} | {metrics['MD']['n']} |"
            )

    table = "\n".join(lines) + "\n"
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(table)
    print(table)
    print(f"Selected: {best[0]}")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
