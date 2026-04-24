"""Shared checkpoint loading for UI tabs. Cached by Streamlit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st
import torch

from data.corpus import BPETokenizer
from mosaic import MoEConfig, MoEModel


@st.cache_resource(show_spinner=False)
def load_checkpoint(ckpt_path: str) -> tuple[Any, Any, MoEConfig] | tuple[None, None, None]:
    """Load (model, tokenizer, config) from a checkpoint path. Returns Nones if missing."""
    path = Path(ckpt_path)
    if not path.exists():
        return None, None, None
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = MoEConfig(**ck["config"])
    model = MoEModel(cfg)
    model.load_state_dict(ck["model_state"])
    model.eval()
    tok = BPETokenizer().load_state_dict(ck["tokenizer"])
    return model, tok, cfg
