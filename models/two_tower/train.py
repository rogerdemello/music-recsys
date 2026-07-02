"""Two-tower training with in-batch sampled-softmax + logQ correction.

For a batch of B positive (user, item) pairs, every other item in the batch is
an implicit negative. Cross-entropy pushes the true item to rank highest. The
**logQ correction** subtracts ``log P(item)`` from the logits to debias the
popularity of in-batch negatives — important on power-law music data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from models.two_tower.model import TwoTowerModel


def _pairs_from_matrix(user_items: sp.csr_matrix) -> tuple[np.ndarray, np.ndarray]:
    coo = user_items.tocoo()
    return coo.row.astype(np.int64), coo.col.astype(np.int64)


def train_two_tower(
    user_items: sp.csr_matrix,
    embedding_dim: int = 64,
    hidden_dim: int = 128,
    dropout: float = 0.1,
    lr: float = 1e-3,
    batch_size: int = 2048,
    epochs: int = 15,
    logq_correction: bool = True,
    seed: int = 42,
    log_every: int = 0,
) -> TwoTowerModel:
    torch.manual_seed(seed)
    n_users, n_items = user_items.shape

    users, items = _pairs_from_matrix(user_items)
    # log Q: empirical item sampling probability for the correction term.
    item_counts = np.bincount(items, minlength=n_items).astype(np.float64)
    log_q = np.log(np.maximum(item_counts / item_counts.sum(), 1e-12))
    log_q_t = torch.tensor(log_q, dtype=torch.float32)

    ds = TensorDataset(torch.from_numpy(users), torch.from_numpy(items))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True)

    model = TwoTowerModel(n_users, n_items, embedding_dim, hidden_dim, dropout)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    for epoch in range(epochs):
        total = 0.0
        for u_batch, i_batch in loader:
            u_emb = model.user_embed(u_batch)          # (B, d)
            i_emb = model.item_embed(i_batch)          # (B, d)
            logits = u_emb @ i_emb.t()                 # (B, B) — in-batch negatives
            if logq_correction:
                logits = logits - log_q_t[i_batch].unsqueeze(0)
            target = torch.arange(u_batch.size(0))     # positives on the diagonal
            loss = F.cross_entropy(logits, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item())
        if log_every and (epoch % log_every == 0 or epoch == epochs - 1):
            print(f"[two_tower] epoch {epoch + 1}/{epochs} loss={total / max(len(loader), 1):.4f}")

    model.eval()
    return model


def export_onnx(model: TwoTowerModel, out_dir: str | Path) -> None:
    """Export each tower to ONNX for framework-independent CPU serving."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, dtype=torch.long)
    for name, tower in (("user_tower", model.user_tower), ("item_tower", model.item_tower)):
        torch.onnx.export(
            tower,
            (dummy,),
            (out / f"{name}.onnx").as_posix(),
            input_names=["ids"],
            output_names=["embedding"],
            dynamic_axes={"ids": {0: "batch"}, "embedding": {0: "batch"}},
            opset_version=17,
        )
