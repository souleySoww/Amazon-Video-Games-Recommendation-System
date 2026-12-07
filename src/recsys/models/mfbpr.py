"""Matrix Factorization trained with BPR (Bayesian Personalized Ranking), from scratch.

For a user u, an observed item i should rank above an unobserved item j. The score is
s(u, i) = <p_u, q_i> + b_i (dot product + item bias). BPR minimizes
-log sigmoid(s_ui - s_uj); negatives j are sampled uniformly from the catalog.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class MFBPR(nn.Module):
    """User/item embedding tables with an item bias; scored by inner product."""

    def __init__(self, n_users: int, n_items: int, dim: int = 64):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, dim)
        self.item_emb = nn.Embedding(n_items, dim)
        self.item_bias = nn.Embedding(n_items, 1)
        nn.init.normal_(self.user_emb.weight, std=0.01)
        nn.init.normal_(self.item_emb.weight, std=0.01)
        nn.init.zeros_(self.item_bias.weight)

    def score(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        p = self.user_emb(users)
        q = self.item_emb(items)
        return (p * q).sum(-1) + self.item_bias(items).squeeze(-1)

    def bpr_loss(self, users: torch.Tensor, pos: torch.Tensor, neg: torch.Tensor) -> torch.Tensor:
        diff = self.score(users, pos) - self.score(users, neg)
        return -nn.functional.logsigmoid(diff).mean()

    @torch.no_grad()
    def export_vectors(self):
        """Return (user_vecs, item_vecs) as float32, augmented so inner product == score.

        The item bias is folded into one extra dimension: the user gets a constant 1 and the
        item gets b_i, so <[p_u, 1], [q_i, b_i]> = <p_u, q_i> + b_i. A FAISS inner-product
        index over item_vecs then ranks exactly by the model score.
        """
        p = self.user_emb.weight.detach().cpu().numpy()
        q = self.item_emb.weight.detach().cpu().numpy()
        b = self.item_bias.weight.detach().cpu().numpy()
        user_vecs = np.hstack([p, np.ones((len(p), 1), dtype=p.dtype)]).astype("float32")
        item_vecs = np.hstack([q, b]).astype("float32")
        return user_vecs, item_vecs


def fit_mfbpr(
    users: np.ndarray,
    pos_items: np.ndarray,
    n_users: int,
    n_items: int,
    dim: int = 64,
    epochs: int = 20,
    batch_size: int = 4096,
    lr: float = 0.01,
    weight_decay: float = 1e-5,
    device: str = "cpu",
    seed: int = 42,
) -> MFBPR:
    """Train MF-BPR on (user_idx, positive item_idx) pairs with uniform negative sampling.

    `weight_decay` is the L2 regularization on the embeddings. The per-epoch mean loss is
    stored on the returned model as `loss_history_`.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = MFBPR(n_users, n_items, dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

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
            j = torch.randint(0, n_items, (len(batch),), device=device)
            loss = model.bpr_loss(u, i, j)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item() * len(batch)
        model.loss_history_.append(running / n)
    return model
