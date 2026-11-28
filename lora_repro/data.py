"""E2E NLG data pipeline, matching the preprocessing in microsoft/LoRA (examples/NLG).

Each training sequence is::

    [MR tokens] <|endoftext|> [" " + sentence tokens] <|endoftext|>
    \\_____ context (no loss) _____/ \\________ completion (loss) ________/
"""
import os
import urllib.request
from collections import OrderedDict

import torch
from torch.utils.data import Dataset

DATA_URL = "https://raw.githubusercontent.com/microsoft/LoRA/main/examples/NLG/data/e2e/{split}.txt"
SPLITS = ("train", "valid", "test")
IGNORE = -100


def download_e2e(data_dir="data/e2e"):
    os.makedirs(data_dir, exist_ok=True)
    for split in SPLITS:
        path = os.path.join(data_dir, f"{split}.txt")
        if not os.path.exists(path):
            urllib.request.urlretrieve(DATA_URL.format(split=split), path)
    return data_dir


def read_split(path):
    """List of (meaning_representation, sentence) pairs from a ``mr||text`` file."""
    pairs = []
    with open(path, encoding="utf8") as f:
        for line in f:
            line = line.strip()
            if line:
                mr, text = line.split("||")
                pairs.append((mr.strip(), text.strip()))
    return pairs


def encode_context(tok, mr):
    return tok(mr)["input_ids"] + [tok.eos_token_id]


def encode_example(tok, mr, text):
    ctx = encode_context(tok, mr)
    comp = tok(" " + text)["input_ids"] + [tok.eos_token_id]
    return {"input_ids": ctx + comp, "labels": [IGNORE] * len(ctx) + comp, "n_ctx": len(ctx)}


class E2EDataset(Dataset):
    def __init__(self, pairs, tok, max_len=1024):
        self.examples = [encode_example(tok, mr, text) for mr, text in pairs]
        too_long = sum(len(e["input_ids"]) > max_len for e in self.examples)
        if too_long:
            raise ValueError(f"{too_long} examples exceed max_len={max_len}")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        return self.examples[i]


def make_collate(pad_id):
    """Right-pad each batch to its longest sequence; padding is masked and never graded."""
    def collate(batch):
        L = max(len(e["input_ids"]) for e in batch)
        ids, labels, mask = [], [], []
        for e in batch:
            n = len(e["input_ids"])
            ids.append(e["input_ids"] + [pad_id] * (L - n))
            labels.append(e["labels"] + [IGNORE] * (L - n))
            mask.append([1] * n + [0] * (L - n))
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labels),
                "attention_mask": torch.tensor(mask)}
    return collate


def group_by_mr(pairs):
    """One entry per unique MR with all of its references, in first-seen order (as in gpt2_decode.py)."""
    groups = OrderedDict()
    for mr, text in pairs:
        groups.setdefault(mr, []).append(text)
    return [{"mr": mr, "refs": refs} for mr, refs in groups.items()]
