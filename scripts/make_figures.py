"""Figures and a markdown summary table from runs/ and results/.

    python scripts/make_figures.py --root /path/with/runs_and_results --out results
"""
import argparse
import glob
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

PAPER = {"LoRA (paper)": [70.4, 8.85, 46.8, 71.8, 2.53], "Full FT (paper)": [68.2, 8.62, 46.2, 71.0, 2.47]}
COLS = ["BLEU", "NIST", "METEOR", "ROUGE_L", "CIDEr"]


def pct(s):
    return [round(s[k] * 100, 1) if k in ("BLEU", "METEOR", "ROUGE_L") else round(s[k], 2) for k in COLS]


def load_scores(results):
    out = {}
    for f in glob.glob(os.path.join(results, "scores", "*.json")):
        out[os.path.basename(f)[:-5]] = json.load(open(f))
    return out


def loss_curves(runs, out):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for name, label in [("lora", "LoRA (r=4)"), ("full", "Full fine-tuning")]:
        path = os.path.join(runs, name, "log.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        t, v = df.dropna(subset=["train_loss"]), df.dropna(subset=["val_loss"])
        ax[0].plot(t["step"], t["train_loss"], label=label, lw=1)
        ax[1].plot(v["step"], v["val_loss"], marker="o", label=label)
    ax[0].set_title("Training loss (label smoothing 0.1)")
    ax[1].set_title("Validation loss")
    for a in ax:
        a.set_xlabel("step")
        a.legend()
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "loss_curves.png"), dpi=150)


def rank_sweep(scores, runs, out):
    rows = []
    for tag, s in scores.items():
        m = re.fullmatch(r"sweep_r(\d+)_lp0\.9", tag)
        if m:
            r = int(m.group(1))
            log = pd.read_csv(os.path.join(runs, f"sweep_r{r}", "log.csv")).dropna(subset=["val_loss"])
            rows.append({"r": r, "trainable_params": 24 * 2 * r * 2048, "BLEU": s["BLEU"] * 100,
                         "val_loss": float(log["val_loss"].iloc[-1])})
    if not rows:
        return None
    df = pd.DataFrame(rows).sort_values("r")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].plot(df["r"], df["BLEU"], marker="o")
    ax[0].set_ylabel("test BLEU")
    ax[1].plot(df["r"], df["val_loss"], marker="o", color="tab:orange")
    ax[1].set_ylabel("validation loss")
    for a in ax:
        a.set_xscale("log", base=2)
        a.set_xticks(df["r"], [str(r) for r in df["r"]])
        a.set_xlabel("LoRA rank r (W_q, W_v)")
        a.grid(alpha=0.3)
    fig.suptitle("Rank sweep, 1 epoch each")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "rank_sweep.png"), dpi=150)
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="directory containing runs/ and results/")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    runs, results = os.path.join(args.root, "runs"), os.path.join(args.root, "results")
    os.makedirs(args.out, exist_ok=True)

    scores = load_scores(results)
    table = dict(PAPER)
    for tag, label in [("authors_lp0.9", "LoRA, authors' checkpoint (ours eval)"), ("lora_lp0.9", "LoRA (ours)"),
                       ("full_lp0.9", "Full FT (ours)"), ("lora_lp0.8", "LoRA (ours), length penalty 0.8")]:
        if tag in scores:
            table[label] = pct(scores[tag])
    print(pd.DataFrame(table, index=COLS).T.to_markdown())

    loss_curves(runs, args.out)
    sweep = rank_sweep(scores, runs, args.out)
    if sweep is not None:
        print(sweep.to_markdown(index=False))
    for name in ("forgetting.json", "latency.json"):
        path = os.path.join(results, name)
        if os.path.exists(path):
            print(name, json.load(open(path)))


if __name__ == "__main__":
    main()
