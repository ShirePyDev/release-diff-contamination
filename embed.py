"""Shared frozen-encoder embedding with an on-disk cache.

The encoder is never fine-tuned. Texts are mean-pooled over the last hidden
state and L2-normalised, so a dot product is cosine similarity.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")


def _key(texts, model):
    h = hashlib.sha256(model.encode())
    for t in texts:
        h.update(t.encode())
        h.update(b"\x00")
    return h.hexdigest()[:16]


def embed_texts(texts: list[str], model: str = DEFAULT_MODEL,
                batch: int = 64, verbose: bool = True) -> np.ndarray:
    path = os.path.join(CACHE_DIR, f"emb_{model.split('/')[-1]}_{_key(texts, model)}.npz")
    if os.path.exists(path):
        if verbose:
            print(f"  cached embeddings: {os.path.basename(path)}")
        return np.load(path)["X"]

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model)
    mod = AutoModel.from_pretrained(model).to(dev).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            b = tok(texts[i:i + batch], padding=True, truncation=True,
                    max_length=256, return_tensors="pt").to(dev)
            h = mod(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            e = (h * m).sum(1) / m.sum(1)
            out.append(torch.nn.functional.normalize(e, dim=1).cpu().numpy())
    X = np.vstack(out).astype(np.float32)
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez_compressed(path, X=X)
    if verbose:
        print(f"  embedded {len(texts)} texts -> {X.shape}  ({os.path.basename(path)})")
    return X
