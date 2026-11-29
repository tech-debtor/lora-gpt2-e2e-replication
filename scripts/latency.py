"""Inference latency: base GPT-2 Medium vs LoRA unmerged vs LoRA merged (paper Section 4.2 / Table 1).

    python scripts/latency.py --run_dir runs/lora

Forward pass, batch size 1, sequence length 128, fp32, as in the paper's latency table. The three models
are timed in interleaved rounds (A, B, C, A, B, C, ...) so that GPU clock drift affects all of them
equally, and the median per-forward time is reported. The merged model has its LoRA wrappers removed,
so it is architecturally identical to the base model.
"""
import argparse
import copy
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from lora_repro.gpt2 import merge_lora  # noqa: E402
from lora_repro.layers import LoRAQKV  # noqa: E402
from lora_repro.models import load_eval_model  # noqa: E402


def unwrap_merged(model):
    merge_lora(model)
    for block in model.transformer.h:
        if isinstance(block.attn.c_attn, LoRAQKV):
            block.attn.c_attn = block.attn.c_attn.base
    return model


@torch.no_grad()
def time_round(model, ids, iters):
    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t = time.perf_counter()
        model(ids)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t) * 1000)
    return times


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_dir", required=True)
    p.add_argument("--seq_len", type=int, default=128)
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--results_dir", default="results")
    args = p.parse_args()
    assert torch.cuda.is_available(), "latency benchmark needs a GPU"

    ids = torch.randint(0, 50000, (1, args.seq_len), device="cuda")
    unmerged = load_eval_model(args.run_dir, "cuda", merge=False)
    merged = unwrap_merged(copy.deepcopy(unmerged))
    base = load_eval_model("base", "cuda")
    models = {"base": base, "lora_unmerged": unmerged, "lora_merged": merged}

    with torch.no_grad():
        assert torch.allclose(merged(ids).logits, unmerged(ids).logits, atol=1e-3)
    times = {k: [] for k in models}
    for m in models.values():
        time_round(m, ids, 20)
    for _ in range(args.rounds):
        for k, m in models.items():
            times[k] += time_round(m, ids, args.iters)

    out = {k: {"median_ms": round(statistics.median(v), 3), "mean_ms": round(statistics.mean(v), 3),
               "std_ms": round(statistics.stdev(v), 3)} for k, v in times.items()}
    out["setup"] = {"gpu": torch.cuda.get_device_name(0), "batch_size": 1, "seq_len": args.seq_len,
                    "dtype": "fp32", "forwards_per_model": args.rounds * args.iters}
    for k, v in times.items():
        print(f"{k:<14} median {statistics.median(v):7.2f} ms   mean {statistics.mean(v):7.2f} ± {statistics.stdev(v):.2f} ms")
    os.makedirs(args.results_dir, exist_ok=True)
    json.dump(out, open(os.path.join(args.results_dir, "latency.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
