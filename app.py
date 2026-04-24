"""MOSAIC Streamlit UI.

Run:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from ui.generate_tab import render as render_generate
from ui.history_tab import render as render_history
from ui.routing_tab import render as render_routing
from ui.theme import ACCENT, MUTED, inject


def main() -> None:
    st.set_page_config(
        page_title="MOSAIC",
        page_icon=None,
        layout="wide",
    )
    inject()

    st.markdown(
        f"""
        <div style="display:flex; align-items:baseline; gap:18px; margin-bottom:8px;">
          <div style="color:{ACCENT}; font-size:22px; letter-spacing:0.25em;">MOSAIC</div>
          <div style="color:{MUTED}; font-size:12px; letter-spacing:0.12em;">
            MIXTURE&nbsp;OF&nbsp;EXPERTS&nbsp;//&nbsp;FROM&nbsp;SCRATCH
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown(f"<div style='color:{MUTED}; font-size:11px; letter-spacing:0.2em;'>"
                    f"CONFIG</div>", unsafe_allow_html=True)
        ckpt_path = st.text_input("checkpoint", value="checkpoints/best.pt")
        history_path = st.text_input("history.json", value="checkpoints/history.json")

    t1, t2, t3 = st.tabs(["history", "live routing", "generate"])
    with t1:
        render_history(Path(history_path))
    with t2:
        render_routing(ckpt_path)
    with t3:
        render_generate(ckpt_path)


if __name__ == "__main__":
    main()
