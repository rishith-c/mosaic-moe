"""Generate tab: sample with top-k/top-p/temp + routing breakdown on the output."""

from __future__ import annotations

import html

import streamlit as st
import torch

from training.generate import generate
from training.routing_probe import RoutingProbe
from ui.model_io import load_checkpoint
from ui.theme import ACCENT, GRID, MUTED, expert_color, pill


def render(default_ckpt: str) -> None:
    st.markdown("### generate")
    ckpt_path = st.text_input("checkpoint", value=default_ckpt, key="gen_ckpt")
    model, tokenizer, cfg = load_checkpoint(ckpt_path)

    if model is None:
        st.info("Load a checkpoint first (train one, then refresh).")
        return

    prompt = st.text_area("prompt", value="the chef simmers", key="gen_prompt", height=80)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        max_new = st.number_input("max_new_tokens", 1, 400, 80, 1)
    with c2:
        temp = st.slider("temperature", 0.05, 2.0, 0.8, 0.05)
    with c3:
        top_k = st.number_input("top_k (0=off)", 0, cfg.vocab_size, 40, 1)
    with c4:
        top_p = st.slider("top_p (0=off)", 0.0, 1.0, 0.9, 0.01)

    go = st.button("sample", type="primary")
    if not go:
        return

    ids = tokenizer.encode(prompt) or [0]
    idx = torch.tensor([ids], dtype=torch.long)
    out = generate(
        model, idx,
        max_new_tokens=int(max_new),
        temperature=float(temp),
        top_k=int(top_k) if top_k > 0 else None,
        top_p=float(top_p) if 0.0 < top_p < 1.0 else None,
    )
    full_ids = out[0].tolist()
    text = tokenizer.decode(full_ids)

    st.markdown("#### output")
    st.code(text or " ", language="text")

    # Routing breakdown over the full generated sequence.
    st.markdown("#### routing over full sequence")
    full = torch.tensor([full_ids[: cfg.block_size]], dtype=torch.long)
    probe = RoutingProbe(model)
    try:
        with torch.no_grad():
            model(full)
        if not probe.layers or probe.layers[0].indices is None:
            st.caption("routing probe returned no data")
            return

        legend = "".join(pill(f"E{i}", expert_color(i)) for i in range(cfg.n_experts))
        st.markdown(
            f"<div class='mosaic-panel'><span class='mosaic-label'>experts</span><br>{legend}</div>",
            unsafe_allow_html=True,
        )
        for layer_idx, layer in enumerate(probe.layers):
            indices = layer.indices.cpu().numpy()
            st.markdown(f"**layer {layer_idx}**")
            row = ['<div style="display:flex; flex-wrap:wrap; gap:4px;">']
            for t, tid in enumerate(full_ids[: indices.shape[0]]):
                tok_str = html.escape(tokenizer.decode([tid]) or " ")
                primary = int(indices[t][0])
                row.append(
                    f"<div class='mosaic-token' style='border-left:3px solid "
                    f"{expert_color(primary)};'>{tok_str}</div>"
                )
            row.append("</div>")
            st.markdown("\n".join(row), unsafe_allow_html=True)
    finally:
        probe.close()
