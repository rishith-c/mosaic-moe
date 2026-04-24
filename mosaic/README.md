# MOSAIC

A hand-rolled Mixture-of-Experts (MoE) decoder-only transformer in PyTorch.

No `megablocks`, no `torch.distributed`, no `transformers`. Single-device.
Built for teaching and clarity; the load-balance and z-loss formulas match
the papers exactly.

## Layout

```
mosaic/
  config.py       MoEConfig + MOSAIC_NANO / MOSAIC_SMALL presets
  expert.py       Per-expert SwiGLU FFN (LLaMA-style w1/w3/w2)
  router.py       TopKRouter with load-balance + z-loss aux losses
  moe_layer.py    Sparse MoE FFN: dispatch + capacity truncation + combine
  attention.py    Causal MHA with RoPE (LLaMA 10000 base)
  model.py        MoEModel: token embed -> blocks -> RMSNorm + tied LM head
  tests/          pytest suite (router / expert / moe_layer / model)
```

## Quick start

```python
import torch
from mosaic import MoEModel, MOSAIC_NANO

model = MoEModel(MOSAIC_NANO)
idx = torch.randint(0, MOSAIC_NANO.vocab_size, (2, 64))
tgt = torch.randint(0, MOSAIC_NANO.vocab_size, (2, 64))
logits, losses = model(idx, targets=tgt)

losses["total_loss"].backward()
# losses keys: ce_loss, load_balance, z_loss, total_loss
```

## Architecture

Each transformer block is pre-norm with a sparse MoE feed-forward:

```
h = x + Attn(RMSNorm(x))      # causal MHA with RoPE
y = h + MoE(RMSNorm(h))        # top-k sparse experts
```

The LM head shares weights with the token embedding (standard LLaMA/GPT trick).

## Routing math (the part people get wrong)

For each token `t` we have router logits `l_{t,e}` for every expert `e`.

1. **Top-k selection.** Pick the `k` largest logits per token:
   ```
   (top_logits_t, top_indices_t) = topk(l_{t, :}, k)
   ```

2. **Softmax over k, NOT over E.** The gates that weight the selected experts
   are computed as:
   ```
   gates_t = softmax(top_logits_t)        # shape (k,), sums to 1
   ```
   This is what Mixtral does. Using softmax over all `E` and then selecting
   would make the gates sum to <1 and bias routing unfairly.

3. **Combine.** Token `t`'s MoE output is:
   ```
   y_t = sum_i  gates_t[i] * Expert_{top_indices_t[i]}(x_t)
   ```
   with a residual connection around the entire MoE layer.

## Load-balance loss (Shazeer 2017 / Switch Transformer)

Naive routing collapses: every token chooses expert 0, others starve. The
differentiable auxiliary loss pushing routing toward uniform is:

```
L_balance = alpha * n_experts * sum_e (f_e * P_e)
```

where

- `f_e = (1/N) * #{tokens whose argmax expert == e}` — fraction of tokens
  assigned to expert `e` via TOP-1 (a discrete count; non-differentiable).
- `P_e = (1/N) * sum_t softmax(l_{t, :})[e]` — mean full-softmax probability
  assigned to expert `e` (continuous; carries gradient into the router).

Both `f_e` and `P_e` sum to 1 over `e`. By Cauchy-Schwarz / Jensen, their
inner product is minimized (= 1/n_experts) when both are uniform, so
`n_experts * sum(f_e * P_e)` has a minimum of `1.0` at perfectly uniform
routing. `alpha` is the `load_balance_coef` in `MoEConfig` (typical: 0.01).

> Only `P_e` is differentiable in this product — `f_e` is a hard count.
> This is intentional: the gradient flows only through the soft part.

## Router z-loss (Zoph et al., ST-MoE 2022)

Even with balance, router logits can grow very large and destabilize softmax
in mixed precision. The z-loss penalizes large router logit norms:

```
L_z = beta * mean_t (log sum_e exp(l_{t,e}))^2
```

It pulls `logsumexp(logits)` toward 0 (i.e., logits toward small values),
which keeps the softmax well-conditioned. `beta` is `z_loss_coef` (typical:
1e-3).

## Capacity factor

Even with the balance loss, routing is stochastic in a batch. Some experts
may momentarily receive more than their fair share. To bound the compute and
memory per expert, we set a per-forward capacity:

```
capacity = ceil(capacity_factor * (B*T) / n_experts)
```

Tokens beyond capacity are **dropped**: the MoE layer returns zero for that
slot, and because the block has a residual connection, the token simply
passes through unchanged. Typical `capacity_factor` is 1.25 during training
and higher during eval to minimize drops.

Set `capacity_factor = math.inf` to disable dropping entirely — useful for
unit tests or small-batch inference.

## Presets

| Preset          | d_model | n_layer | n_experts | top_k |
|-----------------|---------|---------|-----------|-------|
| `MOSAIC_NANO`   | 96      | 2       | 4         | 2     |
| `MOSAIC_SMALL`  | 128     | 4       | 8         | 2     |

Both run comfortably on a laptop CPU or Apple Silicon MPS for teaching.

## References

- Shazeer et al., "Outrageously Large Neural Networks: The Sparsely-Gated
  Mixture-of-Experts Layer" (2017).
- Fedus et al., "Switch Transformer" (2021).
- Zoph et al., "ST-MoE: Designing Stable and Transferable Sparse Expert
  Models" (2022) — z-loss.
- Jiang et al., "Mixtral of Experts" (2024) — modern top-2 SwiGLU MoE.
