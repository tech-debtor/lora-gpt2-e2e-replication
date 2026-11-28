import torch
import torch.nn.functional as F
from transformers import GPT2Config, GPT2LMHeadModel

from lora_repro.data import IGNORE, E2EDataset, encode_example, group_by_mr, make_collate, read_split


def test_split_sizes(e2e_dir):
    sizes = [len(read_split(f"{e2e_dir}/{s}.txt")) for s in ("train", "valid", "test")]
    assert sizes == [42061, 4672, 4693]
    groups = group_by_mr(read_split(f"{e2e_dir}/test.txt"))
    assert len(groups) == 630 and sum(len(g["refs"]) for g in groups) == 4693


def test_format_and_loss_mask(tok, e2e_dir):
    for mr, text in read_split(f"{e2e_dir}/train.txt")[:200]:
        e = encode_example(tok, mr, text)
        assert tok.decode(e["input_ids"]) == f"{mr}<|endoftext|> {text}<|endoftext|>"
        assert tok.decode([t for t in e["labels"] if t != IGNORE]) == f" {text}<|endoftext|>"


def test_padding_is_masked(tok, e2e_dir):
    ds = E2EDataset(read_split(f"{e2e_dir}/train.txt")[:8], tok)
    b = make_collate(tok.eos_token_id)([ds[i] for i in range(8)])
    assert (b["labels"][b["attention_mask"] == 0] == IGNORE).all()


def test_hf_loss_counts_only_completion(tok, e2e_dir):
    torch.manual_seed(0)
    m = GPT2LMHeadModel(GPT2Config(n_layer=1, n_embd=32, n_head=2)).eval()
    ds = E2EDataset(read_split(f"{e2e_dir}/train.txt")[:4], tok)
    b = make_collate(tok.eos_token_id)([ds[i] for i in range(4)])
    with torch.no_grad():
        out = m(**b)
        logits, tgt = out.logits[:, :-1], b["labels"][:, 1:]
        manual = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=IGNORE)
    assert torch.allclose(out.loss, manual, atol=1e-5)
