"""Two-tower retrieval network (PyTorch, CPU).

A user tower and an item tower each map an id (+ optional features) to an
L2-normalized 64-d embedding; the score is their dot product (= cosine). Item
embeddings are exported for the ANN index; the user tower runs at request time.

Kept deliberately small (embedding tables dominate memory, ~tens of MB) so it
trains comfortably on CPU.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Tower(nn.Module):
    def __init__(self, n_ids: int, embedding_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.embedding = nn.Embedding(n_ids, embedding_dim, padding_idx=0)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
        )
        nn.init.normal_(self.embedding.weight, std=0.05)
        with torch.no_grad():
            self.embedding.weight[0].zero_()

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(ids)
        x = self.mlp(x)
        return F.normalize(x, dim=-1)


class TwoTowerModel(nn.Module):
    def __init__(self, n_users: int, n_items: int, embedding_dim: int = 64, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.user_tower = Tower(n_users, embedding_dim, hidden_dim, dropout)
        self.item_tower = Tower(n_items, embedding_dim, hidden_dim, dropout)

    def user_embed(self, user_ids: torch.Tensor) -> torch.Tensor:
        return self.user_tower(user_ids)

    def item_embed(self, item_ids: torch.Tensor) -> torch.Tensor:
        return self.item_tower(item_ids)

    @torch.no_grad()
    def all_item_embeddings(self, n_items: int, batch: int = 4096) -> torch.Tensor:
        self.eval()
        chunks = []
        for start in range(0, n_items, batch):
            ids = torch.arange(start, min(start + batch, n_items), dtype=torch.long)
            chunks.append(self.item_tower(ids))
        return torch.cat(chunks, dim=0)
