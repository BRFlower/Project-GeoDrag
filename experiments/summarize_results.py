"""Collect aggregate DragBench metrics from tuning-matrix logs.

Example:

    python experiments/summarize_results.py \
        --log_root outputs_exp/tune/logs \
        --output reports/tuning_metrics.md
"""

import argparse
import re
from pathlib import Path

METRICS = ["MD", "IF", "DAI_r1", "DAI_r10", "DAI_r20"]
PATTERNS = {
    metric: re.compile(rf"^Mean {metric}: ([0-9.eE+-]+)$", re.MULTILINE)
    for metric in METRICS
}


def parse_log(path):
    text = path.read_text(errors="replace")
    values = {}
    for metric, pattern in PATTERNS.items():
        matches = pattern.findall(text)
        if matches:
            values[metric] = float(matches[-1])
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_root", default="outputs_exp/tune/logs")
    parser.add_argument("--output", default="reports/tuning_metrics.md")
    args = parser.parse_args()

    log_root = Path(args.log_root)
    rows = []
    for log in sorted(log_root.glob("*.log")):
        values = parse_log(log)
        if not values:
            continue
        rows.append((log.stem, values))

    if not rows:
        raise SystemExit(f"No complete metric lines found under {log_root}")

    lines = [
        "| Config | MD ↓ | IF ↑ | DAI_r1 ↓ | DAI_r10 ↓ | DAI_r20 ↓ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, values in rows:
        cells = [f"{values.get(m, float('nan')):.4f}" for m in METRICS]
        lines.append(f"| `{name}` | " + " | ".join(cells) + " |")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    table = "\n".join(lines) + "\n"
    output.write_text(table)
    print(table)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
