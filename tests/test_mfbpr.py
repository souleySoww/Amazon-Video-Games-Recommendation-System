"""Unit tests for the from-scratch MF-BPR model, on tiny synthetic data (CPU)."""

import numpy as np
import torch

from recsys.models.mfbpr import MFBPR, fit_mfbpr


def test_score_shape():
    m = MFBPR(5, 7, dim=4)
    users = torch.tensor([0, 1, 2])
    items = torch.tensor([3, 4, 5])
    assert m.score(users, items).shape == (3,)


def test_export_vectors_are_augmented():
    m = MFBPR(5, 7, dim=4)
    user_vecs, item_vecs = m.export_vectors()
    # dim + 1 extra column folds in the item bias
    assert user_vecs.shape == (5, 5)
    assert item_vecs.shape == (7, 5)
    assert user_vecs.dtype == np.float32


def test_bpr_loss_decreases_on_structured_data():
    n_users, n_items = 15, 20
    users, pos = [], []
    for u in range(n_users):
        block = u % 5
        for it in (2 * block, 2 * block + 1):  # each user likes a fixed item pair
            users.append(u)
            pos.append(it)
    model = fit_mfbpr(
        np.array(users), np.array(pos), n_users, n_items,
        dim=8, epochs=40, batch_size=8, lr=0.05, seed=0,
    )
    assert model.loss_history_[-1] < model.loss_history_[0]
