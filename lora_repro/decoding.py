"""Beam search ported from microsoft/LoRA examples/NLG/src/gpt2_beam.py (batch size 1).

Settings follow the authors: 10 beams, no-repeat 4-grams over generated tokens only, stop tokens
<|endoftext|> (50256) and "\\n\\n" (628), at most 64 new tokens, finished candidates scored as
sum(log p) / length ** length_penalty. Output clean-up follows their gpt2_decode.py.
"""
import inspect
import os
import time

import torch
import torch.nn.functional as F

from .data import encode_context

EOS_IDS = (50256, 628)


def _forward(model, ids, cache):
    params = inspect.signature(model.forward).parameters
    kw = {"cache": cache} if "cache" in params else {"past_key_values": cache}
    out = model(input_ids=ids, use_cache=True, **kw)
    new_cache = getattr(out, "cache", None)
    if new_cache is None:
        new_cache = out.past_key_values
    return out.logits[:, -1, :].float(), new_cache


def _reorder(cache, idx):
    if hasattr(cache, "reorder_cache"):
        cache.reorder_cache(idx)
        return cache
    return tuple(tuple(t.index_select(0, idx) for t in layer) for layer in cache)


def _banned_ngram_tokens(history, n):
    banned = []
    for hyp in history.tolist():
        if len(hyp) + 1 < n:
            banned.append([])
            continue
        prefix = tuple(hyp[len(hyp) - n + 1:])
        banned.append([hyp[i + n - 1] for i in range(len(hyp) - n + 1) if tuple(hyp[i:i + n - 1]) == prefix])
    return banned


@torch.no_grad()
def beam_search(model, prompt_ids, num_beams=10, max_len=64, length_penalty=0.9,
                no_repeat_ngram_size=4, eos_ids=EOS_IDS):
    device = next(model.parameters()).device
    query = torch.tensor([prompt_ids] * num_beams, device=device)
    logits, cache = _forward(model, query, None)
    beam_scores = torch.zeros(num_beams, device=device)
    history, token_id = None, None
    best_score, best_seq = -float("inf"), None
    eos = torch.tensor(eos_ids, device=device)

    for i in range(max_len):
        if i > 0:
            logits, cache = _forward(model, token_id, cache)
        if no_repeat_ngram_size > 0 and history is not None:
            for b, toks in enumerate(_banned_ngram_tokens(history, no_repeat_ngram_size)):
                if toks:
                    logits[b, toks] = -float("inf")
        logprob = torch.log(F.softmax(logits, dim=-1))
        vocab = logprob.shape[-1]
        next_scores = logprob[0] if i == 0 else (beam_scores.unsqueeze(-1) + logprob).view(-1)
        top_scores, top_idx = torch.topk(next_scores, num_beams)
        beam_id, token_id = top_idx // vocab, (top_idx % vocab).unsqueeze(-1)

        cache = _reorder(cache, beam_id)
        beam_scores = top_scores
        history = token_id if history is None else torch.cat([history[beam_id], token_id], dim=1)

        for b in torch.nonzero(torch.isin(history[:, -1], eos)).flatten().tolist():
            score = beam_scores[b].item() / history.shape[1] ** length_penalty
            if score > best_score:
                best_score, best_seq = score, history[b].tolist()
            beam_scores[b] = -float("inf")
        if torch.isinf(beam_scores).all():
            break

    for b in range(num_beams):
        score = beam_scores[b].item() / history.shape[1] ** length_penalty
        if score > best_score:
            best_score, best_seq = score, history[b].tolist()
    return best_seq


def clean_output(tok, ids):
    return tok.decode(ids).split("<|endoftext|>")[0].split("\n\n")[0].strip()


def generate_all(model, tok, groups, out_path, log=print, every=50, **beam_kw):
    """Generate one output per test MR, appending to ``out_path`` so an interrupted run resumes."""
    model.eval()
    done = []
    if os.path.exists(out_path):
        with open(out_path, encoding="utf8") as f:
            done = f.read().split("\n")[:-1]
    if len(done) >= len(groups):
        return done[:len(groups)]
    t0, start = time.time(), len(done)
    with open(out_path, "a", encoding="utf8") as f:
        for i in range(start, len(groups)):
            hyp = clean_output(tok, beam_search(model, encode_context(tok, groups[i]["mr"]), **beam_kw))
            f.write(hyp.replace("\n", " ") + "\n")
            f.flush()
            done.append(hyp)
            if (i + 1) % every == 0 or i + 1 == len(groups):
                rate = (time.time() - t0) / (i + 1 - start)
                log(f"  {i + 1}/{len(groups)} | {rate:.2f} s per input | ETA {rate * (len(groups) - i - 1) / 60:.1f} min")
    return done
