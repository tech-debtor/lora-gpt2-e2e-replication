# LoRA from scratch: replicating Hu et al. (2021) on GPT-2 Medium / E2E NLG

A from-scratch PyTorch replication of **[LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)**
(Hu et al., 2021) on the paper's GPT-2 Medium / E2E NLG Challenge setup. It reproduces the paper's accuracy,
training-efficiency and inference-latency claims, and adds an experiment the paper does not run: how much general
language ability the model loses after fine-tuning (catastrophic forgetting).

The LoRA layers, the GPT-2 integration, the training loop, the beam search and the evaluation pipeline are written
here. There is no `peft`, and `loralib` is only used in one test that checks checkpoint compatibility. Every component
is covered by tests, and everything ran on a single free-tier Colab T4.

## Results

**E2E NLG test set** (630 unique inputs, 4,693 references, official E2E metrics, beam search):

| Model | Trainable params | BLEU | NIST | METEOR | ROUGE-L | CIDEr |
|---|---:|---:|---:|---:|---:|---:|
| Full fine-tuning (paper, Table 3) | 354.92M | 68.2 | 8.62 | 46.2 | 71.0 | 2.47 |
| LoRA (paper, Table 3) | 0.35M\* | 70.4 | 8.85 | 46.8 | 71.8 | 2.53 |
| LoRA, authors' released checkpoint, scored with this repo's evaluation | 0.39M | 70.1 | 8.81 | 46.8 | 71.7 | 2.53 |
| **LoRA, trained with this repo** | **0.39M** | **70.1** | **8.81** | **46.8** | **71.9** | **2.52** |

**The replication matches the paper.** A LoRA adapter trained from scratch with this code scores within 0.3 BLEU of the
paper and essentially identically to the authors' own released checkpoint. Evaluating that checkpoint with this repo's
evaluation code also reproduces the paper's numbers, which validates the evaluation pipeline independently of training.

\* The paper's table says 0.35M, but `r = 4` on `W_q` and `W_v` in 24 layers is 24 × 2 × (1024·4 + 4·1024) =
**393,216** parameters, which is also exactly what the authors' released checkpoint contains.

**Training cost, same GPU (T4), data, batch size and seed:**

| | LoRA (r = 4) | Full fine-tuning | |
|---|---:|---:|---|
| Trainable parameters | 393,216 (0.11%) | 354,823,168 (100%) | 902× fewer |
| Peak GPU memory | 4.65 GB | 8.89 GB | 1.9× less |
| Training throughput | ~3,100 tokens/s | ~1,400 tokens/s | 2.2× faster |
| Time per epoch | ~12.5 min | ~25.5 min | |
| Fine-tuned weights to store | 1.6 MB | ~710 MB (fp16) | ~440× smaller |
| Validation loss after 1 epoch | 1.247 | 1.124 | |

The memory gap on GPT-2 Medium (1.9×) is much smaller than the paper's GPT-3 figure (1.2 TB → 350 GB) because on a
355M-parameter model, activations make up a large share of training memory, and LoRA does not reduce activations.

![Training and validation loss](results/figures/loss_curves.png)

## Additional experiments

**1. Merged LoRA adds no inference latency** (the paper's Section 4.1 claim). Forward pass on GPT-2 Medium, batch size 1, 128 tokens, fp32, T4.
The three models were timed in interleaved rounds, 500 forward passes each, so GPU clock drift affects all of them equally:

| | Median latency |
|---|---:|
| Base GPT-2 Medium | 36.68 ms |
| LoRA, unmerged (`W0 x + B A x`) | 38.54 ms (+5.1%) |
| LoRA, merged (`(W0 + B A) x`) | 36.66 ms (±0%) |

This confirms the paper's claim that merging removes LoRA's inference overhead. Our first benchmark timed each model
in sequence and showed merged LoRA 3 ms *slower* than the base model, which is impossible since the merged model is
identical. GPU clock drift was the cause, and the interleaved benchmark fixes it.

**2. Forgetting: E2E fine-tuning costs general language ability** (not studied in the paper). WikiText-2 test perplexity (sliding window,
1024 tokens of context, stride 512):

| Model | WikiText-2 perplexity |
|---|---:|
| GPT-2 Medium, no fine-tuning | 18.46 |
| LoRA, authors' checkpoint (5 epochs) | 26.83 |
| LoRA, ours (5 epochs) | 27.12 |

Even though LoRA freezes all original weights, the adapted model is noticeably worse at general text, because 0.11% of
new parameters is enough to redirect a model's behaviour. Our adapter and the authors' degrade by the same amount.

![WikiText-2 perplexity](results/figures/forgetting.png)

**3. Which length penalty the paper used.** The paper's appendix lists a beam-search length penalty of 0.9 for E2E,
while the authors' README command uses 0.8. Generating with both:

| Length penalty | BLEU | NIST | METEOR | ROUGE-L | CIDEr |
|---|---:|---:|---:|---:|---:|
| 0.9 (paper appendix) | 70.1 | 8.81 | 46.8 | 71.9 | 2.52 |
| 0.8 (authors' README) | 70.4 | 8.83 | 46.8 | 71.9 | 2.53 |

With 0.8, our model matches the paper's reported numbers almost exactly. That suggests the published results were
generated with the README setting rather than the appendix value.

**Next:** the [pipeline notebook](notebooks/colab_pipeline.ipynb) already contains two more experiments. They are
waiting on GPU time because Colab's free quota ran out:
- Test BLEU for LoRA vs full fine-tuning at a matched 1-epoch budget.
- A rank sweep (r = 1, 4, 16, 64) at 1 epoch per rank.

## What LoRA does

Fine-tuning normally updates every weight. LoRA freezes the pretrained weight `W0` and learns the change as a product of
two thin matrices:

```
h = W0 x + (alpha / r) · B A x        A: r × d (random init),  B: d × r (zero init),  r ≪ d
```

Because `B = 0` at the start, training begins exactly at the pretrained model. Only `A` and `B` get gradients and
optimizer state, which is where the memory and speed savings come from. After training, `B A` is added into `W0`, so the
fine-tuned model is architecturally identical to the original and costs nothing extra at inference.

## Setup

Everything follows the paper and the authors' code ([microsoft/LoRA](https://github.com/microsoft/LoRA), `examples/NLG`):

| | |
|---|---|
| Model | GPT-2 Medium (355M), `openai-community/gpt2-medium` |
| LoRA | `W_q` and `W_v` in all 24 layers, `r = 4`, `alpha = 32`, LoRA dropout 0.1 |
| Data | E2E NLG, the preprocessed files used by the authors (42,061 / 4,672 / 4,693 examples) |
| Format | `MR <|endoftext|> sentence <|endoftext|>`, loss on the sentence only |
| Optimizer | AdamW, lr 2e-4, betas (0.9, 0.999), eps 1e-6, weight decay 0.01, no gradient clipping |
| Schedule | linear decay with 500 warmup steps, 5 epochs, batch size 8 (26,290 steps), seed 110 |
| Loss | cross-entropy with label smoothing 0.1 |
| Decoding | beam 10, no-repeat 4-gram over generated tokens, length penalty 0.9, stop on `<|endoftext|>` or `\n\n`, ≤ 64 tokens |
| Metrics | official E2E Challenge scripts ([tuetschek/e2e-metrics](https://github.com/tuetschek/e2e-metrics)), multi-reference |
| Full fine-tuning | identical recipe with all weights trainable, lr 5e-5 |

**Differences from the authors' setup:** mixed-precision (fp16) training instead of fp32, and dynamic padding instead of
padding every sequence to 512 tokens (the longest E2E example is 133 tokens). The full fine-tuning learning rate (5e-5)
is our choice; the paper's full fine-tuning row comes from Li & Liang (2021).

## Implementation notes

These are the details that decide whether a replication of this paper matches or quietly drifts.

- **GPT-2's fused attention projection.** Hugging Face GPT-2 has no separate `W_q`/`W_v`: a single `Conv1D` (`c_attn`)
  produces `[Q | K | V]`, and its weight is stored as `(in, out)`, the transpose of `nn.Linear`.
  [`LoRAQKV`](lora_repro/layers.py) adds the low-rank update to the Q and V slices only. Merging must transpose `B A`:
  forgetting the transpose still has the right shape for the square Q/V blocks and silently produces wrong outputs
  ([test](tests/test_layers.py)).
- **No hidden dropout.** The authors' GPT-2 has no dropout apart from LoRA's own. Hugging Face's GPT-2 applies 0.1
  dropout in three places by default, and all three are turned off ([`build_model`](lora_repro/train.py)).
- **Beam search ported from the authors' `gpt2_beam.py`.** Hugging Face `generate()` applies `no_repeat_ngram_size` to
  the prompt as well, which blocks phrases E2E outputs need to copy from the input (`price : less than £ 20` → "less than
  £ 20"). [`beam_search`](lora_repro/decoding.py) reproduces the authors' algorithm and is tested token-for-token against
  a verbatim copy of their search loop ([test](tests/test_decoding.py)).
- **Multi-reference evaluation.** The test file has 4,693 lines but only 630 unique inputs. One output is generated per
  unique input and scored against all of its references, as in the official challenge and the authors' `gpt2_decode.py`.
- **Authors' checkpoint conversion.** The released checkpoint uses `loralib.MergedLinear`, which stacks Q and V in one
  `lora_A`/`lora_B` pair applied with a grouped convolution. [`convert_authors_checkpoint`](lora_repro/gpt2.py) splits it
  into this repo's format and is tested against `loralib` itself.
- **Resumable, deterministic training.** Checkpoints include optimizer, scheduler, grad-scaler and RNG state and are
  written atomically, so an interrupted run resumes to bit-identical weights ([test](tests/test_train.py)). Two LoRA
  runs on different Colab machines logged identical losses at every step and the same final validation loss (1.1632).
- **Scoring inside notebooks.** Run from a Colab `!` command, the official scorer stalled indefinitely. A notebook
  command's stdin is an interactive input stream, and one of the scorer's Java subprocesses blocked on it. The scorer now
  runs with stdin detached ([`metrics.py`](lora_repro/metrics.py)).

## Reproducing

**Colab (one T4):** open [`notebooks/colab_pipeline.ipynb`](notebooks/colab_pipeline.ipynb) in Colab and run the cells
in order. Runs are saved to Google Drive when it is mounted, and every step resumes if the runtime disconnects.

**Command line:**

```bash
pip install -r requirements.txt
git clone https://github.com/tuetschek/e2e-metrics          # official scorer (needs Java for METEOR)

python scripts/train.py --mode lora --out_dir runs/lora                    # ~65 min on a T4
python scripts/evaluate.py --model authors   --name authors                # generate + score, ~16 min each
python scripts/evaluate.py --model runs/lora --name lora
python scripts/evaluate.py --model runs/lora --name lora --length_penalty 0.8

python scripts/forgetting.py base=base authors=authors lora_5ep=runs/lora
python scripts/latency.py --run_dir runs/lora

python scripts/train.py --mode full --lr 5e-5 --epochs 1 --out_dir runs/full_1ep
python scripts/train.py --mode lora --r 16 --epochs 1 --out_dir runs/sweep_r16
python scripts/make_figures.py --results results
```

`evaluate.py --no_score` only generates (GPU), and `scripts/score.py` scores saved outputs (CPU only).

**Tests** (CPU, about a minute): `pytest tests`

## Repository layout

```
lora_repro/
  layers.py       LoRALinear (nn.Linear) and LoRAQKV (GPT-2's fused c_attn, Q and V only)
  gpt2.py         inject / merge / save / load adapters, authors' checkpoint conversion
  data.py         E2E data pipeline (authors' preprocessing, loss masking, dynamic padding)
  train.py        training loop for LoRA and full fine-tuning, resumable checkpoints
  decoding.py     beam search ported from the authors' gpt2_beam.py
  metrics.py      official E2E metrics wrapper
  models.py       load the base model, the authors' adapter or a trained run for evaluation
  forgetting.py   WikiText-2 sliding-window perplexity
scripts/          train, evaluate, score, forgetting, latency, make_figures
tests/            30 tests: layers, GPT-2 integration, data, training and resume, decoding vs. the authors' code
notebooks/        Colab pipeline
results/          scores, logs, efficiency and latency measurements, figures
```

## References

- E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, W. Chen.
  [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685). ICLR 2022.
- Authors' code and checkpoints: [microsoft/LoRA](https://github.com/microsoft/LoRA).
- X. L. Li, P. Liang. [Prefix-Tuning: Optimizing Continuous Prompts for Generation](https://arxiv.org/abs/2101.00190).
  ACL 2021 (source of the E2E preprocessing and of the paper's full fine-tuning baseline).
- J. Novikova, O. Dušek, V. Rieser. [The E2E Dataset: New Challenges for End-to-End Generation](https://arxiv.org/abs/1706.09254).
  SIGDIAL 2017.
- D. Biderman et al. [LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673). TMLR 2024.
