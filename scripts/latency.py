"""Inference latency of the base model vs LoRA unmerged vs LoRA merged (paper Section 4.2 / Table 1).

    python scripts/latency.py --run_dir runs/lora

Forward pass, batch size 1, sequence length 128, fp32, as in the paper's latency table.
"""
import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from lora_repro.gpt2 import merge_lora  # noqa: E402
from lora_repro.models import load_eval_model  # noqa: E402


@torch.no_grad()
def time_forward(model, ids, warmup=20, iters=200):
    for _ in range(warmup):
        model(ids)
    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t = time.perf_counter()
        model(ids)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t) * 1000)
    return statistics.mean(times), statistics.stdev(times)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_dir", required=True)
    p.add_argument("--seq_len", type=int, default=128)
    p.add_argument("--results_dir", default="results")
    args = p.parse_args()
    assert torch.cuda.is_available(), "latency benchmark needs a GPU"

    ids = torch.randint(0, 50000, (1, args.seq_len), device="cuda")
    results = {}
    base = load_eval_model("base", "cuda")
    results["base"] = time_forward(base, ids)
    del base
    lora = load_eval_model(args.run_dir, "cuda", merge=False)
    results["lora_unmerged"] = time_forward(lora, ids)
    merge_lora(lora)
    results["lora_merged"] = time_forward(lora, ids)

    out = {k: {"mean_ms": round(m, 3), "std_ms": round(s, 3)} for k, (m, s) in results.items()}
    out["gpu"] = torch.cuda.get_device_name(0)
    for k, (m, s) in results.items():
        print(f"{k:<14} {m:7.2f} ± {s:.2f} ms")
    os.makedirs(args.results_dir, exist_ok=True)
    json.dump(out, open(os.path.join(args.results_dir, "latency.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
