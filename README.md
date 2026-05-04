# MOSAIC: Mixture of Experts, from Scratch

A hand-rolled sparse Mixture-of-Experts decoder-only transformer in PyTorch. No third-party MoE libraries. Every line is meant to be read.

## What problem does this solve

Mixtral 8x7B demonstrated that you can get Llama-70B quality from a model that only activates 13B parameters per token. That is not a parameter trick. It is a routing trick. Every token makes a small classification decision ("which 2 of my 8 experts should handle this?"), and the model learns during training that different experts should specialize in different kinds of inputs.

A dense transformer block sends every token through the same large feed-forward network (FFN). A sparse MoE block replaces that single FFN with N smaller FFNs (the experts) and a router network that picks the top-k of them per token. With N=8 experts and top_k=2, each token pays for 2 experts worth of compute (equivalent to a 1/4-size dense FFN), but the model has access to all 8 experts' parameters. The router decides, per token, which experts to activate. This is conditional computation.

MOSAIC is a teaching-scale reproduction of this idea. About 1500 lines of code, small enough to train on a laptop, explicit enough that you can point to any variable and say what it means.

## How the routing works

The router (`mosaic/router.py`) is a linear projection from the hidden state to N logits, one per expert. The top-k logits are selected, softmax is applied over just those k values, and the resulting gates sum to 1 per token. Two auxiliary losses keep routing healthy during training.

**Load-balance loss** (Shazeer et al., 2017): `L_balance = alpha * N_experts * sum_e(f_e * P_e)`, where `f_e` is the fraction of tokens whose top-1 pick is expert e, and `P_e` is the mean softmax probability assigned to expert e. The minimum occurs at 1.0 when routing is perfectly uniform. `f_e` is non-differentiable (it comes from argmax), but `P_e` is differentiable, so gradients flow through `P_e` while `f_e` weights which directions to push.

**Z-loss** (Zoph et al., ST-MoE 2022): `L_z = beta * mean(logsumexp(logits)^2)`. Router logits can drift to huge magnitudes during training. Softmax does not care about absolute scale, only relative differences, so nothing naturally prevents this. Huge logits lead to unstable softmax, NaN gradients, and dead experts. The z-loss gently pulls the log-sum-exp toward zero without forcing any particular routing pattern.

## How experts and dispatch work

Each expert (`mosaic/expert.py`) is a SwiGLU feed-forward network matching the LLaMA architecture: `SwiGLU(x) = (silu(x @ W1) * (x @ W3)) @ W2`. Three linear projections with no bias, initialized with normal(0, 0.02).

The MoE layer (`mosaic/moe_layer.py`) handles dispatch and combination. It flattens the input to (N, d), gets routing decisions from the router, groups tokens by expert, runs each expert on its assigned tokens, and scatter-adds the weighted outputs back. A capacity factor limits how many tokens each expert can accept per batch. Tokens above capacity are dropped, but they still pass through the residual connection, so information is not lost entirely.

The full model (`mosaic/model.py`) stacks blocks of pre-norm causal self-attention (with RoPE) followed by pre-norm MoE layers. It uses RMSNorm, tied embedding and LM head weights, and accumulates auxiliary losses across all layers.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .                    # torch, numpy, streamlit, altair, matplotlib, rich, tqdm

# one-shot demo (synthetic corpus, 200 iterations, downloads nothing)
python quickstart.py

# full training
python -m training.train_cli --preset nano --iters 2000
python -m training.train_cli --preset small --iters 3000

# benchmarks
python -m benchmarks.dense_vs_moe --preset nano --iters 1500
python -m benchmarks.expert_specialization --ckpt checkpoints/best.pt

# Streamlit UI
streamlit run app.py
```

Runs on macOS (MPS), Linux (CUDA), or CPU.

## Presets

| Preset | d_model | Layers | Heads | Experts | top_k | Block size |
|--------|---------|--------|-------|---------|-------|------------|
| nano   | 96      | 2      | 4     | 4       | 2     | 128        |
| small  | 128     | 4      | 4     | 8       | 2     | 256        |

The nano preset trains a full run in a couple of minutes on CPU. Both use a 32k BPE vocabulary, capacity factor 1.25, load-balance coefficient 0.01, and z-loss coefficient 1e-3.

## Benchmark results

After running the benchmarks on a 100KB synthetic multi-domain corpus:

- **Dense vs MoE**: The dense baseline usually wins on validation cross-entropy at this toy scale. The MoE advantage is in parameter count at matched FLOPs-per-token. Roughly the same per-token compute, significantly more total parameters. That matters at scale; at toy scale it barely matters.
- **Expert specialization**: After about 2000 iterations the routing heatmap shows distinct per-domain expert preferences. One expert consistently wins on cooking tokens, another on weather tokens. The load-balance loss pushes experts to differ, and the data's domain structure determines how they differ.

## Project structure

```
mosaic-moe/
  mosaic/                    # the model
    config.py                # MoEConfig dataclass, MOSAIC_NANO, MOSAIC_SMALL presets
    attention.py             # causal self-attention with rotary position embeddings (RoPE)
    expert.py                # SwiGLU feed-forward expert (LLaMA-style)
    router.py                # TopKRouter with load-balance and z-loss
    moe_layer.py             # token dispatch, capacity truncation, scatter-add combination
    model.py                 # MoEModel: full decoder-only transformer
  data/
    corpus.py                # multi-domain synthetic corpus + BPE tokenizer
  training/
    train.py                 # main training loop
    train_cli.py             # CLI entry point for training
    generate.py              # text generation with top-k, top-p, temperature sampling
    routing_probe.py         # forward hooks to capture routing decisions for analysis
    schedule.py              # AdamW optimizer with cosine warmup schedule
    data_utils.py            # sliding-window batching
  benchmarks/
    dense_model.py           # dense baseline with matched parameter count
    dense_vs_moe.py          # comparative training run
    expert_specialization.py # per-domain routing heatmap analysis
  ui/
    theme.py, history_tab.py, routing_tab.py, generate_tab.py, model_io.py
  app.py                     # Streamlit app
  cli.py                     # CLI: train, generate, benchmark, info
  quickstart.py              # one-shot demo script
  checkpoints/               # trained weights + training history (committed to git)
  pyproject.toml             # installable package config
  requirements.txt
```

## Screenshots / Demo

<!-- Add screenshot: expert specialization heatmap showing per-domain routing preferences -->
<!-- Add screenshot: Streamlit routing tab with per-token expert assignment visualization -->
<!-- Add screenshot: training loss curve comparing dense vs MoE -->

## Limitations

- **Toy scale.** The whole point is clarity over performance. The numbers will not impress anyone, but the concepts transfer to real models.
- **Single device only.** No tensor parallelism, no FSDP, no expert parallelism. A real MoE distributes experts across GPUs, which is where capacity and dropping actually matter.
- **Routing uses Python loops.** The dispatch iterates over k slots and E experts in nested loops. Clear and correct, but not fast. Production systems use grouped GEMMs.
- **Synthetic corpus.** Real text would work the same way, but synthetic data lets you check expert specialization against known ground-truth domains.

## License

MIT.
