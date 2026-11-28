"""Fine-tune GPT-2 Medium on E2E with LoRA or full fine-tuning.

    python scripts/train.py --mode lora --out_dir runs/lora
    python scripts/train.py --mode full --lr 5e-5 --save_every 2500 --out_dir runs/full
"""
import argparse
import os
import sys
from dataclasses import fields

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoTokenizer  # noqa: E402

from lora_repro.data import E2EDataset, download_e2e, group_by_mr, read_split  # noqa: E402
from lora_repro.train import Config, train  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in fields(Config):
        if f.type is bool or isinstance(f.default, bool):
            p.add_argument(f"--{f.name}", type=lambda s: s.lower() in ("1", "true", "yes"), default=f.default)
        else:
            p.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    p.add_argument("--data_dir", default="data/e2e")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = Config(**{f.name: getattr(args, f.name) for f in fields(Config)})
    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    data_dir = download_e2e(args.data_dir)
    train_ds = E2EDataset(read_split(f"{data_dir}/train.txt"), tok)
    valid_pairs = read_split(f"{data_dir}/valid.txt")
    valid_ds = E2EDataset(valid_pairs, tok)
    sample_mrs = [g["mr"] for g in group_by_mr(valid_pairs)[:2]]
    print(cfg)
    train(cfg, tok, train_ds, valid_ds, sample_mrs=sample_mrs)


if __name__ == "__main__":
    main()
