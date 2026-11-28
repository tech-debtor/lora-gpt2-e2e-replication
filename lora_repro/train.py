"""Training loop for LoRA and full fine-tuning of GPT-2 on E2E.

Checkpoints are written atomically and include optimizer, scheduler, grad-scaler and RNG state,
so an interrupted run resumes to bit-identical weights.
"""
import csv
import json
import math
import os
import time
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, get_linear_schedule_with_warmup

from .data import IGNORE, encode_context, make_collate
from .gpt2 import count_params, disable_dropout, inject_lora, load_lora_state_dict, lora_state_dict


@dataclass
class Config:
    mode: str = "lora"                     # "lora" or "full"
    model_name: str = "openai-community/gpt2-medium"
    r: int = 4
    alpha: float = 32
    lora_dropout: float = 0.1
    lr: float = 2e-4
    weight_decay: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_eps: float = 1e-6
    batch_size: int = 8
    epochs: int = 5
    warmup_steps: int = 500
    label_smoothing: float = 0.1
    max_steps: int = 0                     # >0 stops early (smoke tests)
    fp16: bool = True
    log_every: int = 100
    save_every: int = 1000
    eval_subset: int = 0                   # 0 = full validation set
    seed: int = 110
    out_dir: str = "runs/lora"


def build_model(cfg, device, base_model=None):
    """GPT-2 with all built-in dropout disabled (the authors' GPT-2 has none), then LoRA or full."""
    if base_model is None:
        model = GPT2LMHeadModel.from_pretrained(cfg.model_name, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
    else:
        model = disable_dropout(base_model)
    if cfg.mode == "lora":
        inject_lora(model, r=cfg.r, alpha=cfg.alpha, dropout=cfg.lora_dropout)
    elif cfg.mode == "full":
        model.requires_grad_(True)
    else:
        raise ValueError(f"unknown mode {cfg.mode!r}")
    return model.to(device)


def lm_loss(logits, labels, label_smoothing=0.0):
    """Token-averaged next-token cross-entropy over graded positions."""
    logits = logits[:, :-1].float()
    labels = labels[:, 1:]
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1),
                           ignore_index=IGNORE, label_smoothing=label_smoothing)


def epoch_batches(n, batch_size, seed, epoch):
    g = torch.Generator().manual_seed(seed * 1000 + epoch)
    perm = torch.randperm(n, generator=g).tolist()
    return [perm[i:i + batch_size] for i in range(0, n, batch_size)]


def _trainable_state(model, mode):
    return lora_state_dict(model) if mode == "lora" else model.state_dict()


def save_checkpoint(path, model, opt, sched, scaler, step, cfg):
    state = {"step": step, "mode": cfg.mode, "config": asdict(cfg),
             "model": _trainable_state(model, cfg.mode),
             "optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "scaler": scaler.state_dict(),
             "rng_cpu": torch.get_rng_state(),
             "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, model, opt, sched, scaler, mode):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if mode == "lora":
        load_lora_state_dict(model, state["model"])
    else:
        model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    sched.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    torch.set_rng_state(state["rng_cpu"])
    if state["rng_cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["rng_cuda"])
    return state["step"]


@torch.no_grad()
def validation_loss(model, dataset, tok, cfg, device):
    model.eval()
    collate = make_collate(tok.eos_token_id)
    n = cfg.eval_subset or len(dataset)
    total, count = 0.0, 0
    for i in range(0, n, cfg.batch_size):
        b = {k: v.to(device) for k, v in collate([dataset[j] for j in range(i, min(i + cfg.batch_size, n))]).items()}
        with torch.autocast("cuda", dtype=torch.float16, enabled=cfg.fp16 and device == "cuda"):
            logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
        tokens = (b["labels"][:, 1:] != IGNORE).sum().item()
        total += lm_loss(logits, b["labels"]).item() * tokens
        count += tokens
    model.train()
    return total / count


@torch.no_grad()
def greedy_samples(model, tok, mrs, device, max_new_tokens=64):
    model.eval()
    outs = []
    for mr in mrs:
        ids = torch.tensor([encode_context(tok, mr)], device=device)
        gen = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                             do_sample=False, eos_token_id=tok.eos_token_id, pad_token_id=tok.eos_token_id)
        outs.append(tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True).strip())
    model.train()
    return outs


def train(cfg, tok, train_ds, valid_ds, sample_mrs=(), device=None, base_model=None, log=print):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(cfg.out_dir, exist_ok=True)
    ckpt_path = os.path.join(cfg.out_dir, "last.pt")
    use_amp = cfg.fp16 and device == "cuda"

    torch.manual_seed(cfg.seed)
    model = build_model(cfg, device, base_model)
    params = [p for p in model.parameters() if p.requires_grad]
    trainable, total = count_params(model)

    opt = torch.optim.AdamW(params, lr=cfg.lr, betas=(cfg.adam_beta1, cfg.adam_beta2), eps=cfg.adam_eps,
                            weight_decay=cfg.weight_decay)
    steps_per_epoch = math.ceil(len(train_ds) / cfg.batch_size)
    total_steps = cfg.max_steps or cfg.epochs * steps_per_epoch
    sched = get_linear_schedule_with_warmup(opt, cfg.warmup_steps, cfg.epochs * steps_per_epoch)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    step = 0
    if os.path.exists(ckpt_path):
        step = load_checkpoint(ckpt_path, model, opt, sched, scaler, cfg.mode)
        log(f"Resumed from step {step:,}")
    log(f"mode={cfg.mode} | trainable {trainable:,} / {total:,} ({100 * trainable / total:.3f}%) | "
        f"{total_steps:,} steps ({steps_per_epoch:,} per epoch)")

    collate = make_collate(tok.eos_token_id)
    log_path = os.path.join(cfg.out_dir, "log.csv")
    new_log = not os.path.exists(log_path)
    logf = open(log_path, "a", newline="")
    writer = csv.writer(logf)
    if new_log:
        writer.writerow(["step", "epoch", "train_loss", "val_loss", "lr", "tokens_per_sec", "peak_mem_gb"])

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.train()
    run_loss, run_n, run_tokens, t0, t_start, start_step = 0.0, 0, 0, time.time(), time.time(), step

    while step < total_steps:
        epoch, pos = divmod(step, steps_per_epoch)
        for idx in epoch_batches(len(train_ds), cfg.batch_size, cfg.seed, epoch)[pos:]:
            b = {k: v.to(device) for k, v in collate([train_ds[i] for i in idx]).items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
            loss = lm_loss(logits, b["labels"], cfg.label_smoothing)

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1

            run_loss += loss.item(); run_n += 1; run_tokens += b["attention_mask"].sum().item()
            end_of_epoch = step % steps_per_epoch == 0
            finished = step >= total_steps

            if step % cfg.log_every == 0 or finished:
                dt = time.time() - t0
                mem = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
                eta = (time.time() - t_start) / (step - start_step) * (total_steps - step) / 60
                log(f"step {step:>6,}/{total_steps:,} | epoch {epoch + 1} | loss {run_loss / run_n:.4f} | "
                    f"lr {sched.get_last_lr()[0]:.2e} | {run_tokens / dt:,.0f} tok/s | mem {mem:.2f} GB | ETA {eta:.0f} min")
                writer.writerow([step, epoch + 1, round(run_loss / run_n, 5), "", sched.get_last_lr()[0],
                                 round(run_tokens / dt), round(mem, 3)])
                logf.flush()
                run_loss, run_n, run_tokens, t0 = 0.0, 0, 0, time.time()

            if end_of_epoch or finished:
                vl = validation_loss(model, valid_ds, tok, cfg, device)
                log(f"  validation loss after step {step:,}: {vl:.4f}")
                writer.writerow([step, epoch + 1, "", round(vl, 5), "", "", ""])
                logf.flush()
                for mr, out in zip(sample_mrs, greedy_samples(model, tok, sample_mrs, device)):
                    log(f"    MR:  {mr}\n    OUT: {out}")

            if step % cfg.save_every == 0 or end_of_epoch or finished:
                save_checkpoint(ckpt_path, model, opt, sched, scaler, step, cfg)
            if finished:
                break

    logf.close()
    final_path = os.path.join(cfg.out_dir, "final_weights.pt")
    final = (_trainable_state(model, cfg.mode) if cfg.mode == "lora"
             else {k: v.half() for k, v in model.state_dict().items()})
    torch.save(final, final_path)

    metrics_path = os.path.join(cfg.out_dir, "metrics.json")
    metrics = json.load(open(metrics_path)) if os.path.exists(metrics_path) else {}
    metrics.update({"mode": cfg.mode, "trainable_params": trainable, "total_params": total, "steps": step,
                    "final_weights_mb": round(os.path.getsize(final_path) / 1e6, 2), "config": asdict(cfg)})
    if start_step < step:
        metrics.update({"peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None,
                        "sec_per_step_last_session": round((time.time() - t_start) / (step - start_step), 4)})
    json.dump(metrics, open(metrics_path, "w"), indent=2)
    log(f"Done. Final weights: {final_path} ({metrics['final_weights_mb']} MB)")
    return model, metrics
