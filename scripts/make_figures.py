"""Figures and summary tables from the results/ directory.

    python scripts/make_figures.py --results results

Expects results/scores/*.json (from evaluate.py / score.py), results/logs/<run>.csv (training logs),
and optionally results/forgetting.json and results/latency.json.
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

COLS = ["BLEU", "NIST", "METEOR", "ROUGE_L", "CIDEr"]
PAPER = {"LoRA, paper (Table 3)": [70.4, 8.85, 46.8, 71.8, 2.53], "Full FT, paper (Table 3)": [68.2, 8.62, 46.2, 71.0, 2.47]}
OURS = [("authors_lp0.9", "LoRA, authors' released checkpoint"), ("lora_lp0.9", "LoRA, ours (5 epochs)"),
        ("lora_lp0.8", "LoRA, ours (5 epochs), length penalty 0.8"), ("sweep_r4_lp0.9", "LoRA, ours (1 epoch)"),
        ("full_1ep_lp0.9", "Full FT, ours (1 epoch)")]


def fmt(s):
    return [round(s[k] * 100, 1) if k in ("BLEU", "METEOR", "ROUGE_L") else round(s[k], 2) for k in COLS]


def load_scores(results):
    return {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.join(results, "scores", "*.json"))}


def loss_curves(results, out):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for name, label in [("lora", "LoRA, r = 4 (5 epochs)"), ("full_1ep", "Full fine-tuning (1 epoch)"),
                        ("sweep_r4", "LoRA, r = 4 (1 epoch)")]:
        path = os.path.join(results, "logs", f"{name}.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        t, v = df.dropna(subset=["train_loss"]), df.dropna(subset=["val_loss"])
        ax[0].plot(t["step"], t["train_loss"], label=label, lw=1)
        ax[1].plot(v["step"], v["val_loss"], marker="o", label=label)
    ax[0].set_title("Training loss (includes label smoothing 0.1)")
    ax[0].set_ylim(top=3.5)
    ax[1].set_title("Validation loss")
    for a in ax:
        a.set_xlabel("step")
        a.grid(alpha=0.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "loss_curves.png"), dpi=150)
    plt.close(fig)


def rank_sweep(scores, results, out):
    rows = []
    for tag, s in scores.items():
        m = re.fullmatch(r"sweep_r(\d+)_lp0\.9", tag)
        if not m:
            continue
        r = int(m.group(1))
        row = {"r": r, "trainable params": 24 * 2 * r * 2 * 1024, "BLEU": round(s["BLEU"] * 100, 1),
               "NIST": round(s["NIST"], 2), "METEOR": round(s["METEOR"] * 100, 1),
               "ROUGE_L": round(s["ROUGE_L"] * 100, 1), "CIDEr": round(s["CIDEr"], 2)}
        log = os.path.join(results, "logs", f"sweep_r{r}.csv")
        if os.path.exists(log):
            row["val loss"] = float(pd.read_csv(log).dropna(subset=["val_loss"])["val_loss"].iloc[-1])
        rows.append(row)
    if not rows:
        return None
    df = pd.DataFrame(rows).sort_values("r")
    panels = [("BLEU", "test BLEU")] + ([("val loss", "validation loss")] if "val loss" in df else [])
    fig, ax = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 3.6), squeeze=False)
    for a, (col, label) in zip(ax[0], panels):
        a.plot(df["r"], df[col], marker="o")
        a.set_xscale("log", base=2)
        a.set_xticks(df["r"], [str(r) for r in df["r"]])
        a.set_xlabel("LoRA rank r (W_q, W_v)")
        a.set_ylabel(label)
        a.grid(alpha=0.3)
    fig.suptitle("Rank sweep: 1 epoch per rank, everything else fixed")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "rank_sweep.png"), dpi=150)
    plt.close(fig)
    return df


def forgetting(results, out):
    path = os.path.join(results, "forgetting.json")
    if not os.path.exists(path):
        return None
    ppl = json.load(open(path))
    labels = {"base": ("GPT-2 Medium\n(no fine-tuning)", "#888780"),
              "authors": ("LoRA, authors\n(5 epochs)", "#AFA9EC"),
              "lora_5ep": ("LoRA, ours\n(5 epochs)", "#7F77DD"),
              "lora_1ep": ("LoRA, ours\n(1 epoch)", "#534AB7"),
              "full_1ep": ("Full FT, ours\n(1 epoch)", "#D85A30")}
    keys = [k for k in labels if k in ppl]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bars = ax.bar([labels[k][0] for k in keys], [ppl[k] for k in keys], color=[labels[k][1] for k in keys])
    ax.bar_label(bars, fmt="%.1f")
    ax.set_ylim(0, max(ppl[k] for k in keys) * 1.15)
    ax.set_ylabel("WikiText-2 test perplexity")
    ax.set_title("General language modelling after E2E fine-tuning (lower is better)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "forgetting.png"), dpi=150)
    plt.close(fig)
    return ppl


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="results")
    p.add_argument("--out", default=None, help="figure directory (default: <results>/figures)")
    args = p.parse_args()
    out = args.out or os.path.join(args.results, "figures")
    os.makedirs(out, exist_ok=True)

    scores = load_scores(args.results)
    table = dict(PAPER)
    table.update({label: fmt(scores[tag]) for tag, label in OURS if tag in scores})
    print(pd.DataFrame(table, index=COLS).T.to_markdown())

    loss_curves(args.results, out)
    sweep = rank_sweep(scores, args.results, out)
    if sweep is not None:
        print("\n" + sweep.to_markdown(index=False))
    ppl = forgetting(args.results, out)
    if ppl:
        print("\nWikiText-2 perplexity:", ppl)
    lat = os.path.join(args.results, "latency.json")
    if os.path.exists(lat):
        print("Latency:", json.load(open(lat)))


if __name__ == "__main__":
    main()
