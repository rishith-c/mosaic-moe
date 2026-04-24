"""Live-routing tab: enter a prompt and see which experts each token activates."""

from __future__ import annotations

import html

import streamlit as st
import torch

from training.routing_probe import RoutingProbe
from ui.model_io import load_checkpoint
from ui.theme import ACCENT, GRID, INK, MUTED, PANEL, expert_color, pill


def _run_routing(model, tokenizer, prompt: str):
    ids = tokenizer.encode(prompt)
    if not ids:
        return [], None, None
    ids = ids[: model.config.block_size]
    x = torch.tensor(ids, dtype=torch.long).unsqueeze(0)
    probe = RoutingProbe(model)
    try:
        with torch.no_grad():
            model(x)
        return ids, probe, None
    except Exception as e:  # pragma: no cover - defensive UI path
        probe.close()
        return ids, None, str(e)


def _token_text(tokenizer, token_id: int) -> str:
    raw = tokenizer.decode([token_id])
    if not raw.strip():
        return repr(raw)
    return raw


def render(default_ckpt: str) -> None:
    st.markdown("### live routing")
    ckpt_path = st.text_input("checkpoint", value=default_ckpt, key="routing_ckpt")
    model, tokenizer, cfg = load_checkpoint(ckpt_path)

    if model is None:
        st.info("Load a checkpoint first (train one, then refresh).")
        return

    prompt = st.text_area(
        "prompt",
        value="the sky turns crimson before the storm",
        height=80,
        key="routing_prompt",
    )
    if not prompt.strip():
        st.caption("type a prompt above")
        return

    ids, probe, err = _run_routing(model, tokenizer, prompt)
    if err is not None:
        st.error(err)
        return
    if probe is None:
        st.warning("Routing probe returned no layers.")
        return

    try:
        n_experts = cfg.n_experts
        top_k = cfg.top_k

        # Legend.
        legend_html = "".join(
            pill(f"E{i}", expert_color(i)) for i in range(n_experts)
        )
        st.markdown(
            f"<div class='mosaic-panel'><span class='mosaic-label'>experts</span><br>{legend_html}</div>",
            unsafe_allow_html=True,
        )

        # Per-layer grids.
        for layer_idx, layer in enumerate(probe.layers):
            if layer.indices is None or layer.probs_full is None:
                continue
            indices = layer.indices.cpu().numpy()  # (N, top_k)
            probs = layer.probs_full.cpu().numpy()  # (N, E)

            st.markdown(f"#### layer {layer_idx}")
            row_html = ['<div style="display:flex; flex-wrap:wrap; gap:6px;">']
            for t, tid in enumerate(ids):
                tok_str = html.escape(_token_text(tokenizer, tid))
                chosen = indices[t].tolist()
                primary = chosen[0]
                pill_html = "".join(
                    pill(f"E{c}", expert_color(c)) for c in chosen
                )
                block = f"""
                <div class='mosaic-token' style='border-left: 3px solid {expert_color(primary)};'>
                  <div style='color:{INK}; font-size:11px;'>{tok_str}</div>
                  <div style='margin-top:2px;'>{pill_html}</div>
                </div>
                """
                row_html.append(block)
            row_html.append("</div>")
            st.markdown("\n".join(row_html), unsafe_allow_html=True)

            # Per-expert average mass for this layer.
            mean_p = probs.mean(axis=0)
            bar_html = "<div style='display:flex; gap:4px; margin-top:8px;'>"
            for e, v in enumerate(mean_p):
                h = int(max(v * 80, 2))
                bar_html += (
                    f"<div style='display:flex; flex-direction:column; align-items:center;'>"
                    f"<div style='height:{h}px; width:18px; "
                    f"background:{expert_color(e)}; border-radius:2px;'></div>"
                    f"<div style='font-size:10px; color:{MUTED};'>E{e}</div></div>"
                )
            bar_html += "</div>"
            st.markdown(
                f"<div class='mosaic-panel'>"
                f"<div class='mosaic-label'>layer {layer_idx} mean routing</div>"
                f"{bar_html}</div>",
                unsafe_allow_html=True,
            )
    finally:
        probe.close()
