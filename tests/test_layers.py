import copy

import torch
import torch.nn as nn
from transformers.pytorch_utils import Conv1D

from lora_repro.layers import LoRALinear, LoRAQKV

D_IN, D_OUT, R = 64, 48, 4


def make_linear():
    torch.manual_seed(0)
    base = nn.Linear(D_IN, D_OUT)
    return base, base.weight.detach().clone(), LoRALinear(base, r=R, alpha=32)


def test_identical_at_init():
    base, _, lora = make_linear()
    x = torch.randn(8, D_IN)
    assert torch.equal(lora(x), base(x))


def test_only_A_and_B_trainable():
    _, _, lora = make_linear()
    assert {n for n, p in lora.named_parameters() if p.requires_grad} == {"A", "B"}
    assert sum(p.numel() for p in lora.parameters() if p.requires_grad) == R * (D_IN + D_OUT)


def test_first_step_updates_B_only_and_never_W0():
    _, w0, lora = make_linear()
    opt = torch.optim.AdamW([lora.A, lora.B], lr=1e-2)
    loss = ((lora(torch.randn(16, D_IN)) - torch.randn(16, D_OUT)) ** 2).mean()
    loss.backward()
    assert torch.all(lora.A.grad == 0)          # B = 0  ->  dL/dA = 0 on the first step
    assert lora.B.grad.abs().sum() > 0
    assert lora.base.weight.grad is None
    opt.step()
    assert torch.equal(lora.base.weight, w0)


def test_linear_merge_exact_and_reversible():
    _, w0, lora = make_linear()
    with torch.no_grad():
        lora.B.normal_(std=0.1)
    x = torch.randn(8, D_IN)
    before = lora(x)
    lora.merge()
    assert torch.allclose(lora(x), before, atol=1e-5)
    lora.unmerge()
    assert torch.allclose(lora.base.weight, w0, atol=1e-6)


def make_qkv(d=32):
    torch.manual_seed(0)
    layer = LoRAQKV(Conv1D(3 * d, d), r=R, alpha=32).eval()
    with torch.no_grad():
        layer.B_q.normal_(std=0.1)
        layer.B_v.normal_(std=0.1)
    return layer


def test_qkv_adapts_q_and_v_only():
    layer = make_qkv()
    h = torch.randn(2, 5, 32)
    base, out, d = layer.base(h), layer(h), layer.d
    assert not torch.allclose(out[..., :d], base[..., :d])
    assert torch.equal(out[..., d:2 * d], base[..., d:2 * d])
    assert not torch.allclose(out[..., 2 * d:], base[..., 2 * d:])


def test_qkv_merge_uses_conv1d_layout():
    layer = make_qkv()
    x = torch.randn(1, 6, 32)
    expected = layer(x)
    right = copy.deepcopy(layer)
    right.merge()
    assert torch.allclose(right(x), expected, atol=1e-5)

    wrong = copy.deepcopy(layer)
    with torch.no_grad():  # forgetting the transpose still has the right shape for square Q/V blocks
        dq, dv = (wrong.B_q @ wrong.A_q) * wrong.scale, (wrong.B_v @ wrong.A_v) * wrong.scale
        wrong.base.weight += torch.cat([dq, torch.zeros_like(dq), dv], dim=1)
        wrong.merged = True
    assert not torch.allclose(wrong(x), expected, atol=1e-3)


def test_params_follow_base_device_and_dtype():
    with torch.device("meta"):
        layer = LoRAQKV(Conv1D(96, 32))
    assert all(p.device.type == "meta" for p in (layer.A_q, layer.B_q, layer.A_v, layer.B_v))
    half = LoRALinear(nn.Linear(8, 8).half())
    assert half.A.dtype == torch.float16
