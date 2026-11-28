"""Score generated E2E test outputs with the official E2E metrics (CPU only).

    python scripts/score.py results/outputs/lora_lp0.9.txt results/outputs/full_lp0.9.txt

Each output file holds one line per unique test MR (630 lines), as written by evaluate.py.
Scores are saved next to the outputs under <results_dir>/scores/<name>.json.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lora_repro.data import download_e2e, group_by_mr, read_split  # noqa: E402
from lora_repro.metrics import run_e2e_metrics, write_eval_files  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("outputs", nargs="+")
    p.add_argument("--results_dir", default="results")
    p.add_argument("--data_dir", default="data/e2e")
    p.add_argument("--metrics_dir", default="e2e-metrics")
    args = p.parse_args()

    groups = group_by_mr(read_split(f"{download_e2e(args.data_dir)}/test.txt"))
    score_dir = os.path.join(args.results_dir, "scores")
    os.makedirs(score_dir, exist_ok=True)
    ref_path = os.path.join(args.results_dir, "e2e_test_references.txt")
    for path in args.outputs:
        name = os.path.splitext(os.path.basename(path))[0]
        hyps = open(path, encoding="utf8").read().split("\n")[:len(groups)]
        tmp = os.path.join(score_dir, f"{name}_hyp.tmp")
        write_eval_files(groups, hyps, ref_path, tmp)
        scores = run_e2e_metrics(ref_path, tmp, args.metrics_dir)
        os.remove(tmp)
        json.dump(scores, open(os.path.join(score_dir, f"{name}.json"), "w"), indent=2)
        print(f"{name}: " + "  ".join(f"{k} {v:.4f}" for k, v in scores.items()))


if __name__ == "__main__":
    main()
