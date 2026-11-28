"""Applying LoRA to Hugging Face GPT-2, plus adapter save/load/merge helpers."""
import torch

from .layers import LoRAQKV

LORA_KEYS = ("A_q", "B_q", "A_v", "B_v")


def inject_lora(model, r=4, alpha=32, dropout=0.1):
    """Freeze every parameter of a GPT2LMHeadModel and wrap each block's ``c_attn`` with LoRAQKV."""
    model.requires_grad_(False)
    for block in model.transformer.h:
        if isinstance(block.attn.c_attn, LoRAQKV):
            raise RuntimeError("LoRA is already injected into this model")
        block.attn.c_attn = LoRAQKV(block.attn.c_attn, r=r, alpha=alpha, dropout=dropout)
    return model


def lora_modules(model):
    return [m for m in model.modules() if isinstance(m, LoRAQKV)]


def lora_state_dict(model):
    """The adapter: only the A/B matrices."""
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k.rsplit(".", 1)[-1] in LORA_KEYS}


def load_lora_state_dict(model, sd):
    _, unexpected = model.load_state_dict(sd, strict=False)
    if unexpected:
        raise KeyError(f"Unexpected keys: {unexpected}")
    return model


def merge_lora(model):
    for m in lora_modules(model):
        m.merge()


def unmerge_lora(model):
    for m in lora_modules(model):
        m.unmerge()


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def convert_authors_checkpoint(sd, r=4):
    """Convert a microsoft/LoRA GPT-2 checkpoint to this repo's parameter names.

    The authors use ``loralib.MergedLinear(enable_lora=[True, False, True])``: ``lora_A`` is (2r, d)
    with rows [0:r] for Q and [r:2r] for V; ``lora_B`` is (2d, r) with rows [0:d] for Q and [d:2d]
    for V (grouped conv1d with groups=2).
    """
    out = {}
    for k, v in sd.items():
        k = k.replace("module.", "", 1)
        layer, name = k.rsplit(".", 1)
        if name == "lora_A":
            out[f"{layer}.A_q"], out[f"{layer}.A_v"] = v[:r].clone(), v[r:].clone()
        elif name == "lora_B":
            d = v.shape[0] // 2
            out[f"{layer}.B_q"], out[f"{layer}.B_v"] = v[:d].clone(), v[d:].clone()
        else:
            raise KeyError(f"Unexpected key in authors' checkpoint: {k}")
    return out


@torch.no_grad()
def disable_dropout(model):
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    return model
