"""Training-history tab: loss curves + expert utilization over time."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import streamlit as st

from ui.theme import ACCENT, ACCENT_DIM, BG, GRID, INK, MUTED, expert_color, metric


def _load_history(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None


def _loss_chart(history: dict):
    import altair as alt
    import pandas as pd

    df = pd.DataFrame({
        "step": history["step"],
        "ce_loss": history["ce_loss"],
        "load_balance": history["load_balance"],
        "z_loss": history["z_loss"],
        "total_loss": history["total_loss"],
    }).melt(id_vars="step", var_name="series", value_name="loss")

    color_scale = alt.Scale(
        domain=["ce_loss", "load_balance", "z_loss", "total_loss"],
        range=[ACCENT, "#ff5e7e", "#a5ff6b", "#ffb74a"],
    )
    chart = (
        alt.Chart(df)
        .mark_line(strokeWidth=1.2)
        .encode(
            x=alt.X("step:Q", axis=alt.Axis(grid=True, gridColor=GRID, labelColor=MUTED,
                                            titleColor=MUTED)),
            y=alt.Y("loss:Q", scale=alt.Scale(type="log"),
                    axis=alt.Axis(grid=True, gridColor=GRID, labelColor=MUTED,
                                  titleColor=MUTED)),
            color=alt.Color("series:N", scale=color_scale, legend=alt.Legend(
                orient="top", labelColor=INK, titleColor=INK)),
        )
        .properties(height=320, background=BG)
        .configure_view(stroke=GRID)
    )
    return chart


def _val_chart(history: dict):
    import altair as alt
    import pandas as pd

    if not history.get("val_step"):
        return None
    df = pd.DataFrame({
        "step": history["val_step"],
        "val_ce_loss": history["val_ce_loss"],
    })
    chart = (
        alt.Chart(df)
        .mark_line(color=ACCENT, point=alt.OverlayMarkDef(color=ACCENT, size=40))
        .encode(
            x=alt.X("step:Q", axis=alt.Axis(gridColor=GRID, labelColor=MUTED,
                                            titleColor=MUTED)),
            y=alt.Y("val_ce_loss:Q", axis=alt.Axis(gridColor=GRID, labelColor=MUTED,
                                                   titleColor=MUTED)),
        )
        .properties(height=220, background=BG)
        .configure_view(stroke=GRID)
    )
    return chart


def _utilization_chart(history: dict):
    import altair as alt
    import pandas as pd

    util = history.get("expert_utilization") or []
    if not util:
        return None
    arr = np.asarray(util)  # (T, n_experts)
    n_experts = arr.shape[1]
    # Downsample to ~400 points for chart perf.
    if arr.shape[0] > 400:
        idx = np.linspace(0, arr.shape[0] - 1, 400).astype(int)
        arr = arr[idx]
        steps = [history["step"][i] for i in idx]
    else:
        steps = history["step"][: arr.shape[0]]

    rows = []
    for i, step in enumerate(steps):
        for e in range(n_experts):
            rows.append({"step": step, "expert": f"E{e}", "util": float(arr[i, e])})
    df = pd.DataFrame(rows)

    color_scale = alt.Scale(
        domain=[f"E{i}" for i in range(n_experts)],
        range=[expert_color(i) for i in range(n_experts)],
    )
    chart = (
        alt.Chart(df)
        .mark_area(opacity=0.85)
        .encode(
            x=alt.X("step:Q", axis=alt.Axis(gridColor=GRID, labelColor=MUTED,
                                            titleColor=MUTED)),
            y=alt.Y("util:Q", stack="normalize",
                    axis=alt.Axis(gridColor=GRID, labelColor=MUTED, titleColor=MUTED,
                                  format=".0%"), title="share of router mass"),
            color=alt.Color("expert:N", scale=color_scale,
                            legend=alt.Legend(orient="top", labelColor=INK,
                                              titleColor=INK)),
            order=alt.Order("expert:N"),
        )
        .properties(height=300, background=BG)
        .configure_view(stroke=GRID)
    )
    return chart


def render(history_path: Path) -> None:
    history = _load_history(history_path)
    st.markdown("### training history")
    if history is None:
        st.info(f"No history at `{history_path}`. Run `python -m training.train_cli` first.")
        return

    cols = st.columns(4)
    with cols[0]:
        metric("iters", f"{len(history.get('step', []))}")
    with cols[1]:
        ce = history.get("ce_loss") or [float("nan")]
        metric("latest ce", f"{ce[-1]:.3f}" if ce else "n/a")
    with cols[2]:
        val = history.get("val_ce_loss") or []
        metric("best val ce", f"{min(val):.3f}" if val else "n/a")
    with cols[3]:
        cfg = history.get("config", {})
        metric("n_experts", str(cfg.get("n_experts", "-")))

    st.markdown("#### losses")
    st.altair_chart(_loss_chart(history), use_container_width=True)

    st.markdown("#### validation cross-entropy")
    val_chart = _val_chart(history)
    if val_chart is not None:
        st.altair_chart(val_chart, use_container_width=True)
    else:
        st.caption("no validation points yet")

    st.markdown("#### expert utilization (normalized share)")
    util_chart = _utilization_chart(history)
    if util_chart is not None:
        st.altair_chart(util_chart, use_container_width=True)
    else:
        st.caption("no expert utilization recorded")
