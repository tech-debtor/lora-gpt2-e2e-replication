"""WikiText-2 test perplexity before and after fine-tuning on E2E.

    python scripts/forgetting.py base=base authors=authors lora=runs/lora full=runs/full

Results are merged into <results_dir>/forgetting.json.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from lora_repro.forgetting import load_wikitext2_test, perplexity  # noqa: E402
from lora_repro.models import MODEL_NAME, load_eval_model  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", nargs="+", help="name=spec pairs; spec is base, authors or a run directory")
    p.add_argument("--results_dir", default="results")
    p.add_argument("--cache_dir", default="checkpoints")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    ids = tok(load_wikitext2_test(), return_tensors="pt").input_ids
    print(f"WikiText-2 test: {ids.size(1):,} tokens")

    os.makedirs(args.results_dir, exist_ok=True)
    path = os.path.join(args.results_dir, "forgetting.json")
    results = json.load(open(path)) if os.path.exists(path) else {}
    for item in args.models:
        name, spec = item.split("=", 1)
        model = load_eval_model(spec, device, cache_dir=args.cache_dir)
        results[name] = round(perplexity(model, ids), 3)
        print(f"{name}: perplexity {results[name]:.2f}")
        json.dump(results, open(path, "w"), indent=2)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
