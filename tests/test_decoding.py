import math
import os
import shutil

import pytest
import torch
import torch.nn.functional as F
from transformers import GPT2Config, GPT2LMHeadModel
from transformers.pytorch_utils import Conv1D

from lora_repro.data import group_by_mr, read_split
from lora_repro.decoding import _forward, _reorder, beam_search
from lora_repro.forgetting import perplexity
from lora_repro.gpt2 import convert_authors_checkpoint
from lora_repro.layers import LoRAQKV
from lora_repro.metrics import run_e2e_metrics, write_eval_files


def authors_beam(model, query, num_beams, eval_len, length_penalty, no_repeat_ngram_size, eos_token_id):
    """microsoft/LoRA examples/NLG/src/gpt2_beam.py `beam()` for batch size 1; only model/cache calls adapted."""
    def _calc_banned_ngram_tokens(prev_input_ids, num_hypos, n, cur_len):
        if cur_len + 1 < n:
            return [[] for _ in range(num_hypos)]
        generated = [{} for _ in range(num_hypos)]
        for idx in range(num_hypos):
            gen_tokens = prev_input_ids[idx].tolist()
            for ngram in zip(*[gen_tokens[i:] for i in range(n)]):
                generated[idx][tuple(ngram[:-1])] = generated[idx].get(tuple(ngram[:-1]), []) + [ngram[-1]]
        start = cur_len + 1 - n
        return [generated[h].get(tuple(prev_input_ids[h, start:cur_len].tolist()), []) for h in range(num_hypos)]

    def _add_beam_candidate(best_score, best_sequence, beam_scores, history, eos=None):
        last = history[:, -1]
        for i in range(num_beams):
            if eos is None or last[i] in eos:
                cur_len = history.shape[-1]
                score = beam_scores.view(-1)[i] / cur_len ** length_penalty
                if 0 not in best_score or best_score[0] < score:
                    best_score[0] = score
                    best_sequence[0][:cur_len] = history[i]
                beam_scores.view(-1)[i] = -float("inf")

    q = query.repeat(1, num_beams).view(num_beams, -1)
    beam_scores = torch.zeros((1, num_beams))
    best_sequence = torch.zeros((1, eval_len), dtype=torch.long)
    best_score, history, token_id, past = {}, None, None, None
    for i in range(eval_len):
        logits, past = _forward(model, q if i == 0 else token_id, past)
        if no_repeat_ngram_size > 0 and history is not None:
            for j, banned in enumerate(_calc_banned_ngram_tokens(history, num_beams, no_repeat_ngram_size, i)):
                logits[j, banned] = -float("inf")
        logprob = torch.log(F.softmax(logits, dim=-1))
        vocab = logprob.shape[-1]
        if i == 0:
            next_scores = logprob.view(1, num_beams, -1)[:, 0, :]
        else:
            next_scores = (beam_scores.unsqueeze(-1) + logprob.view(1, num_beams, -1)).view(1, -1)
        next_scores, next_tokens = torch.topk(next_scores, num_beams, dim=1, largest=True, sorted=True)
        beam_id = (next_tokens // vocab).view(-1)
        token_id = (next_tokens % vocab).view(-1).unsqueeze(-1)
        past = _reorder(past, beam_id)
        beam_scores = next_scores
        history = token_id if history is None else torch.cat((history[beam_id], token_id), dim=1)
        _add_beam_candidate(best_score, best_sequence, beam_scores, history, eos=eos_token_id)
    _add_beam_candidate(best_score, best_sequence, beam_scores, history)
    return best_sequence[0].tolist()


@pytest.mark.parametrize("lp,seed", [(0.9, 0), (0.8, 1), (1.0, 2), (0.9, 3)])
def test_beam_search_matches_authors(lp, seed):
    torch.manual_seed(seed)
    m = GPT2LMHeadModel(GPT2Config(n_layer=2, n_embd=32, n_head=2, vocab_size=24)).eval()
    for p in range(4):
        prompt = torch.randint(8, 24, (6,), generator=torch.Generator().manual_seed(100 * seed + p)).tolist()
        ours = beam_search(m, prompt, num_beams=10, max_len=20, length_penalty=lp, eos_ids=(3, 7))
        theirs = authors_beam(m, torch.tensor([prompt]), 10, 20, lp, 4, [3, 7])
        assert ours == theirs[:len(ours)]


def test_no_repeated_4grams():
    torch.manual_seed(5)
    m = GPT2LMHeadModel(GPT2Config(n_layer=1, n_embd=16, n_head=2, vocab_size=12)).eval()
    out = beam_search(m, [5, 6, 7], num_beams=4, max_len=40, eos_ids=(0,))
    grams = [tuple(out[i:i + 4]) for i in range(len(out) - 3)]
    assert len(grams) == len(set(grams))


def test_authors_checkpoint_conversion_matches_loralib():
    loralib = pytest.importorskip("loralib")
    torch.manual_seed(0)
    d, r = 16, 4
    ref = loralib.MergedLinear(d, 3 * d, r=r, lora_alpha=32, enable_lora=[True, False, True],
                               fan_in_fan_out=True, merge_weights=False)
    ref.eval()
    with torch.no_grad():
        ref.lora_B.normal_()
    conv = Conv1D(3 * d, d)
    with torch.no_grad():
        conv.weight.copy_(ref.weight)
        conv.bias.copy_(ref.bias)
    ours = LoRAQKV(conv, r=r, alpha=32).eval()
    sd = convert_authors_checkpoint({"module.c.lora_A": ref.lora_A.detach(), "module.c.lora_B": ref.lora_B.detach()}, r=r)
    with torch.no_grad():
        for k in ("A_q", "B_q", "A_v", "B_v"):
            getattr(ours, k).copy_(sd[f"c.{k}"])
    x = torch.randn(3, 5, d)
    assert torch.allclose(ours(x), ref(x), atol=1e-5)


def test_sliding_window_perplexity_matches_direct():
    torch.manual_seed(0)
    m = GPT2LMHeadModel(GPT2Config(n_layer=1, n_embd=32, n_head=2, vocab_size=50, n_positions=64)).eval()
    ids = torch.randint(0, 50, (1, 40))
    with torch.no_grad():
        direct = math.exp(m(ids, labels=ids).loss.item())
    assert abs(perplexity(m, ids, max_length=64, stride=32) - direct) < 1e-3


@pytest.mark.skipif(shutil.which("java") is None or not os.path.isdir(os.environ.get("E2E_METRICS_DIR", "e2e-metrics")),
                    reason="needs Java and a clone of tuetschek/e2e-metrics")
def test_official_metrics(tmp_path, e2e_dir):
    groups = group_by_mr(read_split(f"{e2e_dir}/test.txt"))[:60]
    mdir = os.environ.get("E2E_METRICS_DIR", "e2e-metrics")
    write_eval_files(groups, [g["refs"][0] for g in groups], tmp_path / "r.txt", tmp_path / "h.txt")
    assert run_e2e_metrics(str(tmp_path / "r.txt"), str(tmp_path / "h.txt"), mdir)["BLEU"] > 0.9
    write_eval_files(groups, ["the food is good ." for _ in groups], tmp_path / "r.txt", tmp_path / "h.txt")
    assert run_e2e_metrics(str(tmp_path / "r.txt"), str(tmp_path / "h.txt"), mdir)["BLEU"] < 0.2
