"""General language-modelling ability after fine-tuning: WikiText-2 test perplexity."""
import math

import torch
import torch.nn.functional as F


def load_wikitext2_test():
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    return "\n\n".join(ds["text"])


@torch.no_grad()
def perplexity(model, input_ids, max_length=1024, stride=512):
    """Sliding-window perplexity: every token is scored once, with up to ``max_length`` tokens of context."""
    device = next(model.parameters()).device
    n = input_ids.size(1)
    nll, count, prev_end = 0.0, 0, 0
    for begin in range(0, n, stride):
        end = min(begin + max_length, n)
        new = end - prev_end
        ids = input_ids[:, begin:end].to(device)
        target = ids.clone()
        target[:, :-new] = -100
        logits = model(ids).logits[:, :-1].float()
        tgt = target[:, 1:]
        nll += F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1),
                               ignore_index=-100, reduction="sum").item()
        count += (tgt != -100).sum().item()
        prev_end = end
        if end == n:
            break
    return math.exp(nll / count)
