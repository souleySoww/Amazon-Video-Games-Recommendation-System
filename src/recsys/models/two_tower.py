"""Two-tower retrieval model (from scratch, PyTorch).

A user tower and an item tower each map an id to a d-dim vector (embedding, optionally
followed by a small MLP). Relevance = dot product. Training uses **in-batch negatives**:
within a batch of (user, positive item) pairs, each user's positive is the correct class
among all items in the batch, optimized with softmax cross-entropy. Every other positive in
the batch doubles as a negative, which makes training cheap and is the standard two-tower
retrieval objective.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class Tower(nn.Module):
    """id -> embedding -> optional MLP -> d-dim vector."""

    def __init__(self, n: int, dim: int, hidden: int | None = None):
        super().__init__()
        self.emb = nn.Embedding(n, dim)
        nn.init.normal_(self.emb.weight, std=0.01)
        if hidden:
            self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, dim))
        else:
            self.mlp = None

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        v = self.emb(ids)
        return self.mlp(v) if self.mlp is not None else v


class TwoTower(nn.Module):
    def __init__(self, n_users: int, n_items: int, dim: int = 64, hidden: int | None = None):
        super().__init__()
        self.user_tower = Tower(n_users, dim, hidden)
        self.item_tower = Tower(n_items, dim, hidden)

    def in_batch_logits(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        """[B, B] logits; entry (r, c) = user r vs item of row c (diagonal is the positive)."""
        u = self.user_tower(users)
        i = self.item_tower(items)
        return u @ i.t()

    @torch.no_grad()
    def _export(self, tower: Tower, n: int, device: str, batch: int) -> np.ndarray:
        self.eval()
        chunks = []
        for start in range(0, n, batch):
            ids = torch.arange(start, min(start + batch, n), device=device)
            chunks.append(tower(ids).cpu().numpy())
        return np.vstack(chunks).astype("float32")

    def export_item_vectors(
        self, n_items: int, device: str = "cpu", batch: int = 4096
    ) -> np.ndarray:
        return self._export(self.item_tower, n_items, device, batch)

    def export_user_vectors(
        self, n_users: int, device: str = "cpu", batch: int = 4096
    ) -> np.ndarray:
        return self._export(self.user_tower, n_users, device, batch)


def fit_two_tower(
    users: np.ndarray,
    pos_items: np.ndarray,
    n_users: int,
    n_items: int,
    dim: int = 64,
    hidden: int | None = None,
    epochs: int = 20,
    batch_size: int = 4096,
    lr: float = 0.01,
    weight_decay: float = 1e-5,
    temperature: float = 1.0,
    device: str = "cpu",
    seed: int = 42,
) -> TwoTower:
    """Train the two-tower model on (user_idx, positive item_idx) pairs with in-batch negatives.

    `temperature` scales the logits before softmax. Per-epoch mean loss is stored on the
    returned model as `loss_history_`.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = TwoTower(n_users, n_items, dim, hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    users_t = torch.as_tensor(np.array(users, dtype=np.int64))  # np.array copies -> writable
    pos_t = torch.as_tensor(np.array(pos_items, dtype=np.int64))
    n = len(users_t)
    model.loss_history_ = []

    for _ in range(epochs):
        perm = rng.permutation(n)
        running = 0.0
        for start in range(0, n, batch_size):
            batch = perm[start:start + batch_size]
            u = users_t[batch].to(device)
            i = pos_t[batch].to(device)
            logits = model.in_batch_logits(u, i) / temperature
            target = torch.arange(len(batch), device=device)
            loss = loss_fn(logits, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item() * len(batch)
        model.loss_history_.append(running / n)
    return model
