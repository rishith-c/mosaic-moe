# Expert specialization

For each domain we feed held-out sentences through the trained model and
average the router softmax across all tokens in all layers.

![heatmap](specialization_heatmap.png)

## Per-domain routing probability

| domain | E0 | E1 | E2 | E3 |
|--------|-----|-----|-----|-----|
| weather | 0.257 | 0.202 | 0.276 | 0.265 |
| cooking | 0.228 | 0.249 | 0.234 | 0.289 |
| animals | 0.242 | 0.250 | 0.249 | 0.258 |
| colors | 0.309 | 0.214 | 0.219 | 0.258 |
| numbers | 0.279 | 0.271 | 0.225 | 0.226 |
| places | 0.299 | 0.220 | 0.253 | 0.228 |

## Specialization score

Normalized entropy gap vs uniform: **0.004** (routing is close to uniform; little specialization).

- Uniform entropy (log 4): 1.386
- Average per-domain entropy: 1.380

Score = 1 - avg_entropy / uniform_entropy. 0 = no specialization, 1 = perfect
specialization (each domain routes to exactly one expert).

## What this means

If you see different experts firing for different domains, the model learned
a domain structure without being told about it. The load-balance loss pushed
experts away from each other; the token stream provided the signal that
determines *which* expert covers *which* domain.
