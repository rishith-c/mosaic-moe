# MOSAIC — Mixture of Experts, From Scratch

A hand-rolled sparse Mixture-of-Experts decoder-only transformer in PyTorch.
No third-party MoE libraries, no magic. Every line is meant to be read.

```
MOSAIC
mixture of experts // from scratch
```

---

## Why this exists

Mixtral 8x7B showed the world that you could get Llama-70B quality out of a
model that only activates 13B parameters per token. That's not a parameter
trick — it's a *routing* trick. Every token makes a tiny classification
decision ("which 2 of my 8 experts should handle me?"), and the model learns
during training that different experts should specialize in different kinds
of inputs.

This repo is a teaching-scale reproduction. 6 lines of math, ~1500 lines of
code, small enough to train on a laptop, explicit enough that you can point
to any variable and say what it means.

---

## What MoE actually is

A **dense** transformer block looks like:

```
x -> Attention -> FFN -> output
```

Every token pays for the full FFN. A 400-dim FFN is 400 * 4*400 = 640k
multiplies per token per block.

A **sparse MoE** block replaces one big FFN with N smaller FFNs (the
*experts*) and a *router* that picks the top-k of them per token:

```
x -> Attention -> Router(x) -> top_k experts -> weighted sum -> output
```

With N=8 experts and top_k=2, each token pays for 2 experts' worth of
compute (same as a 2/8 = 1/4-size dense FFN) but the model has access to
*all* 8 experts' parameters. The router decides, per-token, which ones to
use. That's conditional compute.

The catch: you have to keep routing healthy. If all tokens route to
expert 0, you have a dense model with 7 dead experts. Two losses fix that.

---

## Load balancing: the Shazeer formula

From Shazeer et al. 2017 (refined by Switch Transformer):

```
L_balance = alpha * N_experts * sum_e ( f_e * P_e )
```

where:

- **`f_e`** = fraction of tokens for which expert `e` wins the top-1
  argmax. Sums to 1 over experts.
- **`P_e`** = mean router softmax probability on expert `e`, averaged over
  tokens. Also sums to 1.
- **`alpha`** = coefficient (0.01 is standard).

Why the `N_experts` factor? If routing is perfectly uniform, both `f_e` and
`P_e` equal `1/N`, their product is `1/N^2`, summed over N experts gives
`1/N`. Multiplying by N gives a minimum of **1.0**, so the loss has a clean
floor. Deviate from uniform in either quantity and it grows.

Why multiply `f_e` by `P_e`? Because `f_e` is non-differentiable (argmax),
but `P_e` is. The gradient flows through `P_e`; `f_e` acts as a weight on
*which directions* to push.

Implemented in `mosaic/router.py`.

---

## Z-loss math (ST-MoE)

From Zoph et al. 2022 ("ST-MoE"):

```
L_z = beta * mean_t ( logsumexp_e(logits_{t,e}) )^2
```

Router logits can drift to huge magnitudes during training (softmax doesn't
care about absolute scale, only relative differences). Huge logits mean
unstable softmax, NaN gradients, and dead experts. The z-loss gently pulls
`logsumexp(logits)` toward 0 without forcing any particular routing
behaviour.

Coefficient `beta = 1e-3` is standard.

Implemented in `mosaic/router.py`.

---

## Capacity factor

Even with perfect load balance on average, some *batches* will have more
tokens wanting expert 3 than expert 3 can fit. Distributed training needs
fixed-size buffers, so we set a per-expert capacity:

```
capacity = ceil(capacity_factor * (B*T) / N_experts)
```

Tokens above capacity get dropped — their contribution to the MoE output is
zero, but the residual stream still carries the attention output forward,
so they're not lost entirely.

- `capacity_factor = 1.0` → drop the moment any expert goes above its share.
- `capacity_factor = 1.25` → 25% headroom (Switch Transformer default).
- `capacity_factor = inf`  → no dropping (easier for tiny experiments).

Implemented in `mosaic/moe_layer.py`.

---

## Quickstart

```bash
# install
pip install -e .

# one-shot demo (downloads nothing; synthetic corpus, 200 iters)
python quickstart.py

# full training
python -m training.train_cli --preset nano --iters 2000
python -m training.train_cli --preset small --iters 3000

# benchmarks
python -m benchmarks.dense_vs_moe --preset nano --iters 1500
python -m benchmarks.expert_specialization --ckpt checkpoints/best.pt

# UI
streamlit run app.py
```

All outputs land in `checkpoints/` and `benchmarks/`. Nothing is ignored by
git.

---

## Presets

| preset | d_model | n_layer | n_head | n_experts | top_k | block_size |
|--------|---------|---------|--------|-----------|-------|------------|
| nano   | 96      | 2       | 4      | 4         | 2     | 128        |
| small  | 128     | 4       | 4      | 8         | 2     | 256        |

`nano` trains a full run in a couple of minutes on CPU.

---

## Benchmark results

See `benchmarks/dense_vs_moe.md` and `benchmarks/specialization.md` after
running the benchmarks. On a 100KB synthetic corpus:

- **Dense vs MoE**: dense usually wins on val ce at this scale. The MoE's
  wins are in param count at matched FLOPs-per-token — roughly the same
  per-token compute, significantly more total parameters. That matters at
  scale; at toy scale it barely matters.
- **Expert specialization**: after ~2000 iters the heatmap shows distinct
  per-domain expert preferences. E.g. one expert consistently wins on
  cooking tokens, another on weather. The load-balance loss pushes experts
  to differ; the data's domain structure determines *how* they differ.

The benchmarks will be honest even when the numbers aren't flattering.
That's the point of having benchmarks.

---

## Project structure

```
mosaic-moe/
  mosaic/                    # model (another agent owns this)
    config.py                # MoEConfig, MOSAIC_NANO, MOSAIC_SMALL
    attention.py             # CausalSelfAttention (RoPE)
    expert.py                # SwiGLU expert
    router.py                # TopKRouter + aux losses
    moe_layer.py             # dispatch + combine
    model.py                 # MoEModel
  data/
    corpus.py                # multi-domain synthetic corpus + BPETokenizer
  training/
    train.py                 # train_moe(...) main loop
    train_cli.py             # python -m training.train_cli
    generate.py              # sampling with top-k/top-p/temperature
    routing_probe.py         # forward hooks to capture routing state
    schedule.py              # AdamW + cosine warmup
    data_utils.py            # sliding-window batching
    tests/                   # pytest: corpus, tokenizer, train step
  benchmarks/
    dense_model.py           # dense baseline (matched params)
    dense_vs_moe.py          # comparative training run
    expert_specialization.py # domain heatmap
  ui/
    theme.py, history_tab.py, routing_tab.py, generate_tab.py, model_io.py
  app.py                     # streamlit run app.py
  cli.py                     # `mosaic` CLI (train / generate / benchmark / info)
  quickstart.py
  requirements.txt
  pyproject.toml
  checkpoints/               # NOT git-ignored; ship trained weights here
```

---

## Limitations

- **Toy scale.** The whole point is clarity over performance. Numbers
  won't impress anyone; the concepts will.
- **Single device.** No tensor parallelism, no FSDP, no expert parallelism.
  A real MoE has experts living on different GPUs — that's where capacity
  and dropping actually matter.
- **Routing is O(k * E) Python loops.** Clear, not fast. Production uses
  grouped GEMMs.
- **Synthetic corpus.** Real text would work the same way; we use synthetic
  because it lets us check specialization against known ground truth
  (domains).

---

## License

MIT. Use it, learn from it, break it.
