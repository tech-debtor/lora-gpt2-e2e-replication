"""Load models for evaluation: the pretrained base, the authors' released adapter, or a trained run."""
import json
import os
import urllib.request

import torch
from transformers import GPT2LMHeadModel

from .gpt2 import convert_authors_checkpoint, inject_lora, load_lora_state_dict, merge_lora

MODEL_NAME = os.environ.get("BASE_MODEL", "openai-community/gpt2-medium")
AUTHORS_URL = "https://github.com/microsoft/LoRA/releases/download/GPT-2/gpt2_md_lora_e2e.pt"


def load_eval_model(spec, device, cache_dir="checkpoints", model_name=MODEL_NAME, merge=True):
    """``spec`` is "base", "authors", or the path to a run directory produced by ``train``."""
    model = GPT2LMHeadModel.from_pretrained(model_name)
    if spec == "base":
        pass
    elif spec == "authors":
        os.makedirs(cache_dir, exist_ok=True)
        path = os.path.join(cache_dir, "gpt2_md_lora_e2e.pt")
        if not os.path.exists(path):
            urllib.request.urlretrieve(AUTHORS_URL, path)
        inject_lora(model, r=4, alpha=32, dropout=0.0)
        load_lora_state_dict(model, convert_authors_checkpoint(torch.load(path, map_location="cpu")))
    elif os.path.isdir(spec):
        cfg = json.load(open(os.path.join(spec, "metrics.json")))["config"]
        weights = torch.load(os.path.join(spec, "final_weights.pt"), map_location="cpu")
        if cfg["mode"] == "lora":
            inject_lora(model, r=cfg["r"], alpha=cfg["alpha"], dropout=0.0)
            load_lora_state_dict(model, weights)
        else:
            model.load_state_dict({k: v.float() for k, v in weights.items()})
    else:
        raise ValueError(f"unknown model spec {spec!r}")
    model.to(device).eval()
    if merge:
        merge_lora(model)
    return model
