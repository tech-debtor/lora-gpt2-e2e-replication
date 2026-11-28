"""Generate on the E2E test set with beam search and score with the official E2E metrics.

    python scripts/evaluate.py --model authors --name authors
    python scripts/evaluate.py --model runs/lora --name lora --length_penalty 0.9

Outputs go to <results_dir>/outputs/<name>_lp<penalty>.txt and scores to
<results_dir>/scores/<name>_lp<penalty>.json. Generation resumes if interrupted.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from lora_repro.data import download_e2e, group_by_mr, read_split  # noqa: E402
from lora_repro.decoding import generate_all  # noqa: E402
from lora_repro.metrics import run_e2e_metrics, write_eval_files  # noqa: E402
from lora_repro.models import MODEL_NAME, load_eval_model  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help='"base", "authors", or a run directory')
    p.add_argument("--name", required=True)
    p.add_argument("--length_penalty", type=float, default=0.9)
    p.add_argument("--num_beams", type=int, default=10)
    p.add_argument("--results_dir", default="results")
    p.add_argument("--data_dir", default="data/e2e")
    p.add_argument("--metrics_dir", default="e2e-metrics")
    p.add_argument("--cache_dir", default="checkpoints")
    p.add_argument("--no_score", action="store_true", help="only generate; score later with scripts/score.py")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    groups = group_by_mr(read_split(f"{download_e2e(args.data_dir)}/test.txt"))

    tag = f"{args.name}_lp{args.length_penalty}"
    out_dir, score_dir = os.path.join(args.results_dir, "outputs"), os.path.join(args.results_dir, "scores")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(score_dir, exist_ok=True)
    hyp_path = os.path.join(out_dir, f"{tag}.txt")

    print(f"{args.name}: {len(groups)} test inputs, model={args.model}")
    model = load_eval_model(args.model, device, cache_dir=args.cache_dir)
    hyps = generate_all(model, tok, groups, hyp_path, length_penalty=args.length_penalty, num_beams=args.num_beams)
    if args.no_score:
        return

    ref_path = os.path.join(args.results_dir, "e2e_test_references.txt")
    scored_hyp_path = os.path.join(score_dir, f"{tag}_hyp.tmp")
    write_eval_files(groups, hyps, ref_path, scored_hyp_path)
    scores = run_e2e_metrics(ref_path, scored_hyp_path, args.metrics_dir)
    os.remove(scored_hyp_path)
    json.dump(scores, open(os.path.join(score_dir, f"{tag}.json"), "w"), indent=2)
    print(f"{args.name}: " + "  ".join(f"{k} {v:.4f}" for k, v in scores.items()))


if __name__ == "__main__":
    main()
