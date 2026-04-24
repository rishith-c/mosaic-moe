"""Lab-aesthetic theme helpers for the Streamlit UI.

Dark charcoal background, cyan accent, monospace everywhere.
"""

from __future__ import annotations

import streamlit as st

BG = "#0f1115"
PANEL = "#151920"
INK = "#e6e8eb"
MUTED = "#7a7f8a"
ACCENT = "#00d2ff"
ACCENT_DIM = "#0b6d85"
GRID = "#222832"

EXPERT_PALETTE = [
    "#00d2ff",
    "#ff5e7e",
    "#a5ff6b",
    "#ffb74a",
    "#c08bff",
    "#64e3d2",
    "#ff8f5a",
    "#7ea6ff",
    "#ffe06b",
    "#d97cff",
    "#6bffc0",
    "#ff6b6b",
]


def expert_color(i: int) -> str:
    return EXPERT_PALETTE[i % len(EXPERT_PALETTE)]


def inject() -> None:
    """Inject custom CSS. Call once at the top of app.py."""
    st.markdown(
        f"""
        <style>
        html, body, [class^="css"] {{
            font-family: 'JetBrains Mono', 'SF Mono', Menlo, monospace !important;
        }}
        .stApp {{ background: {BG}; color: {INK}; }}
        .stTabs [data-baseweb="tab-list"] {{ gap: 4px; }}
        .stTabs [data-baseweb="tab"] {{
            background: {PANEL};
            color: {MUTED};
            border: 1px solid {GRID};
            border-bottom: none;
            font-family: 'JetBrains Mono', monospace;
            text-transform: uppercase;
            font-size: 12px;
            letter-spacing: 0.1em;
            padding: 8px 16px;
        }}
        .stTabs [aria-selected="true"] {{
            background: {BG};
            color: {ACCENT};
            border-color: {ACCENT_DIM};
        }}
        [data-testid="stSidebar"] {{
            background: {PANEL};
            border-right: 1px solid {GRID};
        }}
        .mosaic-panel {{
            background: {PANEL};
            border: 1px solid {GRID};
            padding: 12px 16px;
            border-radius: 4px;
            margin-bottom: 12px;
        }}
        .mosaic-label {{
            color: {MUTED};
            font-size: 10px;
            letter-spacing: 0.2em;
            text-transform: uppercase;
        }}
        .mosaic-value {{ color: {ACCENT}; font-size: 22px; }}
        .mosaic-pill {{
            display: inline-block;
            padding: 2px 8px;
            margin: 2px;
            border-radius: 3px;
            font-size: 12px;
            color: #111;
        }}
        .mosaic-token {{
            display: inline-block;
            margin: 2px;
            padding: 4px 6px;
            border-radius: 3px;
            border: 1px solid {GRID};
            background: {PANEL};
            font-size: 12px;
        }}
        h1, h2, h3 {{ color: {INK}; font-weight: 500; letter-spacing: 0.02em; }}
        code, pre {{ background: {PANEL} !important; color: {ACCENT} !important; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def metric(label: str, value: str) -> None:
    st.markdown(
        f"""
        <div class="mosaic-panel">
          <div class="mosaic-label">{label}</div>
          <div class="mosaic-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def pill(text: str, color: str) -> str:
    return f'<span class="mosaic-pill" style="background:{color};">{text}</span>'
