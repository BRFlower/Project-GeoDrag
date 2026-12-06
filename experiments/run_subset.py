"""Run DragBench inference on a fixed case list.

Example (official environment):

    conda activate geodrag
    python experiments/run_subset.py \
        --benchmark_path datasets/DragBench \
        --cfg_file_name configs/exp_fusion_p2.yaml \
        --output outputs_exp/fusion_p2_tune \
        --case_list experiments/subset_cases.txt
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fire  # noqa: E402

from inference_dragbench import evaluate  # noqa: E402


def run(benchmark_path, cfg_file_name, output, case_list, **kwargs):
    """Thin wrapper around :func:`inference_dragbench.evaluate`."""
    return evaluate(
        benchmark_path=benchmark_path,
        cfg_file_name=cfg_file_name,
        output=output,
        case_list=str(case_list),
        **kwargs,
    )


if __name__ == "__main__":
    fire.Fire(run)
