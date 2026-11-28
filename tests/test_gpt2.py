import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from lora_repro.gpt2 import (count_params, inject_lora, load_lora_state_dict, lora_modules, lora_state_dict,
                             merge_lora, unmerge_lora)

R = 4
CFG = GPT2Config(n_layer=2, n_embd=64, n_head=4, vocab_size=100, n_positions=32)


def tiny():
    torch.manual_seed(0)
    return GPT2LMHeadModel(CFG).eval()


def ids():
    return torch.randint(0, 100, (2, 16), generator=torch.Generator().manual_seed(1))


def randomize_B(model):
    with torch.no_grad():
        for m in lora_modules(model):
            m.B_q.normal_(std=0.1)
            m.B_v.normal_(std=0.1)


def test_injection_does_not_change_outputs():
    m, x = tiny(), ids()
    before = m(x).logits
    inject_lora(m, r=R).eval()
    assert torch.equal(m(x).logits, before)


def test_gpt2_medium_trainable_count():
    with torch.device("meta"):
        m = inject_lora(GPT2LMHeadModel(GPT2Config(n_layer=24, n_embd=1024, n_head=16)), r=4)
    trainable, _ = count_params(m)
    assert trainable == 393_216  # 24 layers x {Q, V} x (1024*4 + 4*1024)


def test_only_lora_parameters_train():
    m = inject_lora(tiny(), r=R, dropout=0.0)
    frozen = {n: p.detach().clone() for n, p in m.named_parameters() if not p.requires_grad}
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    x, losses = ids(), []
    m.train()
    for _ in range(30):
        loss = m(x, labels=x).loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.9 * losses[0]
    for n, p in m.named_parameters():
        if n in frozen:
            assert torch.equal(p, frozen[n]), n


def test_merge_and_unmerge():
    m = inject_lora(tiny(), r=R).eval()
    randomize_B(m)
    w0 = [l.base.weight.detach().clone() for l in lora_modules(m)]
    x = ids()
    before = m(x).logits
    merge_lora(m)
    assert torch.allclose(m(x).logits, before, atol=1e-4)
    unmerge_lora(m)
    assert all(torch.allclose(l.base.weight, w, atol=1e-6) for l, w in zip(lora_modules(m), w0))


def test_adapter_roundtrip():
    m = inject_lora(tiny(), r=R).eval()
    randomize_B(m)
    x, sd = ids(), lora_state_dict(m)
    assert len(sd) == CFG.n_layer * 4
    fresh = load_lora_state_dict(inject_lora(tiny(), r=R).eval(), sd)
    assert torch.equal(fresh(x).logits, m(x).logits)


def test_double_injection_refused():
    m = inject_lora(tiny())
    with pytest.raises(RuntimeError):
        inject_lora(m)
