import copy
import csv
import os

import pytest
import torch
import torch.nn.functional as F
from transformers import GPT2Config, GPT2LMHeadModel

from lora_repro.data import E2EDataset, read_split
from lora_repro.layers import LoRAQKV
from lora_repro.train import Config, build_model, lm_loss, train

quiet = lambda *a, **k: None  # noqa: E731


@pytest.fixture(scope="module")
def setup(tok, e2e_dir):
    torch.manual_seed(0)
    base = GPT2LMHeadModel(GPT2Config(n_layer=2, n_embd=64, n_head=4))
    return (base, E2EDataset(read_split(f"{e2e_dir}/train.txt")[:64], tok),
            E2EDataset(read_split(f"{e2e_dir}/valid.txt")[:16], tok))


def cfg(out_dir, **kw):
    base = dict(batch_size=8, epochs=3, warmup_steps=2, log_every=5, save_every=5, fp16=False,
                out_dir=str(out_dir), lr=1e-2)
    base.update(kw)
    return Config(**base)


def test_only_lora_dropout_active(tmp_path, setup):
    m = build_model(cfg(tmp_path), "cpu", copy.deepcopy(setup[0]))
    active = [d for d in m.modules() if isinstance(d, torch.nn.Dropout) and d.p > 0]
    lora_dropouts = [l.dropout for l in m.modules() if isinstance(l, LoRAQKV)]
    assert len(active) == 2 and all(any(a is d for d in lora_dropouts) for a in active)


def test_label_smoothing_matches_authors_formula():
    torch.manual_seed(0)
    logits, labels = torch.randn(2, 6, 50), torch.randint(0, 50, (2, 6))
    labels[:, :2] = -100
    lp = F.log_softmax(logits[:, :-1].reshape(-1, 50), -1)
    tgt = labels[:, 1:].reshape(-1)
    keep = tgt != -100
    nll = -lp[keep].gather(1, tgt[keep].unsqueeze(1)).squeeze(1)
    assert torch.allclose(lm_loss(logits, labels, 0.1), (0.9 * nll - 0.1 * lp[keep].mean(-1)).mean(), atol=1e-6)


def test_lora_training_reduces_loss(tmp_path, tok, setup):
    base, tr, va = setup
    _, metrics = train(cfg(tmp_path, max_steps=24), tok, tr, va, device="cpu", base_model=copy.deepcopy(base), log=quiet)
    rows = [r for r in csv.DictReader(open(tmp_path / "log.csv")) if r["train_loss"]]
    assert float(rows[-1]["train_loss"]) < float(rows[0]["train_loss"])
    assert metrics["trainable_params"] == 2 * 2 * 4 * 128


def test_resume_is_bit_exact(tmp_path, tok, setup):
    base, tr, va = setup
    run = lambda d, n: train(cfg(d, max_steps=n), tok, tr, va, device="cpu",  # noqa: E731
                             base_model=copy.deepcopy(base), log=quiet)[0]
    straight = run(tmp_path / "a", 20)
    run(tmp_path / "b", 10)
    resumed = run(tmp_path / "b", 20)
    a = {n: p for n, p in straight.named_parameters() if p.requires_grad}
    b = {n: p for n, p in resumed.named_parameters() if p.requires_grad}
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_full_finetune_mode(tmp_path, tok, setup):
    base, tr, va = setup
    _, metrics = train(cfg(tmp_path, mode="full", lr=1e-3, max_steps=6), tok, tr, va, device="cpu",
                       base_model=copy.deepcopy(base), log=quiet)
    assert metrics["trainable_params"] == metrics["total_params"]
    assert os.path.exists(tmp_path / "final_weights.pt")
