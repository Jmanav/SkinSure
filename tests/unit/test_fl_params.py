"""Tests for the FL parameter-exchange helper and seeding.

Tiny CPU model with BatchNorm; no checkpoints, no dataset, no flwr import.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.federated.params import (
    exchanged_keys,
    get_exchanged_ndarrays,
    local_only_keys,
    set_exchanged_ndarrays,
)
from src.training.train_utils import set_seed


def tiny_model() -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(3, 4, 3, padding=1),
        nn.BatchNorm2d(4),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(4 * 4 * 4, 5),
    )


def train_steps(model: nn.Module, n: int, seed: int) -> None:
    """Run n forward passes in train mode (updates BN stats and num_batches_tracked)."""
    g = torch.Generator().manual_seed(seed)
    model.train()
    with torch.no_grad():
        for _ in range(n):
            model(torch.randn(2, 3, 4, 4, generator=g))


def fedavg(client_arrays: list[list[np.ndarray]], weights: list[int]) -> list[np.ndarray]:
    """Weighted mean per layer, as flwr's FedAvg aggregate() does."""
    total = sum(weights)
    return [
        sum(arrs[i] * w for arrs, w in zip(client_arrays, weights)) / total
        for i in range(len(client_arrays[0]))
    ]


def test_exchanged_keys_are_float_and_include_bn_stats():
    model = tiny_model()
    keys = exchanged_keys(model)
    state = model.state_dict()
    assert all(torch.is_floating_point(state[k]) for k in keys)
    assert "1.running_mean" in keys and "1.running_var" in keys
    assert "1.num_batches_tracked" not in keys
    assert local_only_keys(model) == ["1.num_batches_tracked"]
    arrays = get_exchanged_ndarrays(model)
    assert len(arrays) == len(keys)
    assert all(np.issubdtype(a.dtype, np.floating) for a in arrays)
    # Key order follows state_dict order.
    assert keys == [k for k in state if k in set(keys)]


def test_get_set_round_trip_is_exact():
    src = tiny_model()
    train_steps(src, 3, seed=0)
    dst = tiny_model()
    set_exchanged_ndarrays(dst, get_exchanged_ndarrays(src))
    for k in exchanged_keys(src):
        assert torch.equal(src.state_dict()[k], dst.state_dict()[k]), k
    # dst never trained: its own counter is untouched by the transfer.
    assert dst.state_dict()["1.num_batches_tracked"].item() == 0


def test_fedavg_keeps_each_clients_own_num_batches_tracked():
    set_seed(0)
    a, b = tiny_model(), tiny_model()
    b.load_state_dict(a.state_dict())
    train_steps(a, 3, seed=1)
    train_steps(b, 7, seed=2)
    assert a.state_dict()["1.num_batches_tracked"].item() == 3
    assert b.state_dict()["1.num_batches_tracked"].item() == 7

    agg = fedavg([get_exchanged_ndarrays(a), get_exchanged_ndarrays(b)], [30, 70])
    set_exchanged_ndarrays(a, agg)
    set_exchanged_ndarrays(b, agg)

    # Integer buffers are local: never averaged (would have been 5.8 -> 5).
    assert a.state_dict()["1.num_batches_tracked"].item() == 3
    assert b.state_dict()["1.num_batches_tracked"].item() == 7
    assert a.state_dict()["1.num_batches_tracked"].dtype == torch.int64
    # Float entries (incl. BN running stats) are the aggregate on both clients.
    for k, expected in zip(exchanged_keys(a), agg):
        assert torch.allclose(a.state_dict()[k], torch.from_numpy(expected)), k
        assert torch.equal(a.state_dict()[k], b.state_dict()[k]), k


def test_length_mismatch_raises():
    model = tiny_model()
    arrays = get_exchanged_ndarrays(model)
    with pytest.raises(ValueError):
        set_exchanged_ndarrays(model, arrays[:-1])
    # The old behaviour (every state_dict entry, incl. num_batches_tracked) is rejected too.
    full = [v.cpu().numpy() for v in model.state_dict().values()]
    with pytest.raises(ValueError):
        set_exchanged_ndarrays(model, full)


def test_shape_mismatch_raises():
    model = tiny_model()
    arrays = get_exchanged_ndarrays(model)
    arrays[0] = np.zeros((1,), dtype=np.float32)
    with pytest.raises(ValueError):
        set_exchanged_ndarrays(model, arrays)


def test_set_casts_to_model_dtype_and_accepts_readonly_arrays():
    model = tiny_model()
    arrays = [a.astype(np.float64) for a in get_exchanged_ndarrays(model)]
    for a in arrays:
        a.setflags(write=False)  # flwr's parameters_to_ndarrays yields read-only arrays
    set_exchanged_ndarrays(model, arrays)
    assert all(model.state_dict()[k].dtype == torch.float32 for k in exchanged_keys(model))


def test_set_seed_makes_model_init_identical():
    set_seed(123)
    m1 = tiny_model()
    set_seed(123)
    m2 = tiny_model()
    for (k1, v1), (k2, v2) in zip(m1.state_dict().items(), m2.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2), k1
    set_seed(124)
    m3 = tiny_model()
    assert not torch.equal(m1.state_dict()["0.weight"], m3.state_dict()["0.weight"])
