"""Unit tests for the from-scratch Two-Tower model, on tiny synthetic data (CPU)."""

import numpy as np
import torch

from recsys.models.two_tower import TwoTower, fit_two_tower


def test_in_batch_logits_is_square_batch():
    m = TwoTower(5, 7, dim=4)
    users = torch.tensor([0, 1, 2])
    items = torch.tensor([3, 4, 5])
    assert m.in_batch_logits(users, items).shape == (3, 3)


def test_export_item_vectors_shape():
    m = TwoTower(5, 7, dim=4)
    iv = m.export_item_vectors(7)
    assert iv.shape == (7, 4)
    assert iv.dtype == np.float32


def test_loss_decreases_on_structured_data():
    n_users, n_items = 15, 20
    users, pos = [], []
    for u in range(n_users):
        block = u % 5
        for it in (2 * block, 2 * block + 1):
            users.append(u)
            pos.append(it)
    model = fit_two_tower(
        np.array(users), np.array(pos), n_users, n_items,
        dim=8, epochs=50, batch_size=8, lr=0.05, seed=0,
    )
    assert model.loss_history_[-1] < model.loss_history_[0]
