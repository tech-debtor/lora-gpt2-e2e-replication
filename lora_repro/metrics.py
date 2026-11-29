"""Official E2E NLG Challenge metrics (tuetschek/e2e-metrics)."""
import os
import re
import subprocess
import sys

METRICS = ("BLEU", "NIST", "METEOR", "ROUGE_L", "CIDEr")


def write_eval_files(groups, hyps, ref_path, hyp_path):
    """References grouped per MR and separated by blank lines; one system output per line."""
    if len(groups) != len(hyps):
        raise ValueError(f"{len(groups)} inputs but {len(hyps)} outputs")
    with open(ref_path, "w", encoding="utf8") as rf, open(hyp_path, "w", encoding="utf8") as hf:
        for g, h in zip(groups, hyps):
            for r in g["refs"]:
                rf.write(r + "\n")
            rf.write("\n")
            hf.write(h + "\n")


def run_e2e_metrics(ref_path, hyp_path, metrics_dir="e2e-metrics"):
    # stdin is detached: inside a notebook "!" command the inherited stdin is an interactive input
    # stream, and the scorer's Java subprocesses can block on it indefinitely.
    out = subprocess.run([sys.executable, os.path.join(metrics_dir, "measure_scores.py"), "-p", ref_path, hyp_path],
                         stdin=subprocess.DEVNULL, capture_output=True, text=True)
    text = out.stdout + out.stderr
    scores = {k: float(v) for k, v in re.findall(r"(BLEU|NIST|METEOR|ROUGE_L|CIDEr):\s*([0-9.]+)", text.split("SCORES:")[-1])}
    if set(scores) != set(METRICS):
        raise RuntimeError("e2e-metrics failed:\n" + text[-3000:])
    return scores
