"""Conversion between a model's state_dict and the ndarray list Flower exchanges.

Only floating-point state_dict entries are exchanged: trainable parameters plus
float buffers such as BatchNorm ``running_mean`` / ``running_var``. Integer and
bool buffers (BatchNorm ``num_batches_tracked``, index buffers such as Swin's
``relative_position_index``) stay local to each model and are never sent or
aggregated.

Why: FedAvg computes a weighted mean in floating point. Averaging the int64
``num_batches_tracked`` counters and truncating the result back to int64 is not
a meaningful operation, and index buffers must never be averaged at all.

Every ndarray <-> state_dict conversion in the FL code path (client
get/set, the server's initial parameters, the final-model reconstruction in
``scripts/run_fl_simulation.py``) must go through this module so that the key
order is identical everywhere.

This module deliberately does not import ``flwr`` so it can be unit-tested and
used without Flower installed.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn


def exchanged_keys(model: nn.Module) -> list[str]:
    """Ordered state_dict keys that are exchanged with the FL server.

    The order is the model's own ``state_dict()`` order, filtered to floating
    point tensors. Two models of the same architecture always produce the same
    list.
    """
    return [k for k, v in model.state_dict().items() if torch.is_floating_point(v)]


def local_only_keys(model: nn.Module) -> list[str]:
    """Ordered state_dict keys that are never exchanged (non-float buffers)."""
    return [k for k, v in model.state_dict().items() if not torch.is_floating_point(v)]


def get_exchanged_ndarrays(model: nn.Module) -> list[np.ndarray]:
    """Return the exchanged entries as CPU ndarrays, in ``exchanged_keys`` order."""
    state = model.state_dict()
    return [state[k].detach().cpu().numpy().copy() for k in exchanged_keys(model)]


def set_exchanged_ndarrays(model: nn.Module, arrays: list[np.ndarray]) -> None:
    """Load ``arrays`` (in ``exchanged_keys`` order) into ``model``.

    Only the exchanged (floating point) entries are replaced; the model's own
    integer/bool buffers are left untouched. Each array is cast to the dtype of
    the tensor it replaces.

    Raises:
        ValueError: if the number of arrays differs from the number of exchanged
            keys, or if any array's shape does not match its target tensor.
    """
    keys = exchanged_keys(model)
    if len(arrays) != len(keys):
        raise ValueError(
            f"Received {len(arrays)} parameter arrays but the model exchanges "
            f"{len(keys)} floating-point state_dict entries. The sender and "
            f"receiver must both use src.federated.params.exchanged_keys()."
        )

    current = model.state_dict()
    new_state: OrderedDict[str, torch.Tensor] = OrderedDict(current)
    for key, arr in zip(keys, arrays):
        target = current[key]
        # np.array(copy=True) also makes read-only buffers (as produced by
        # flwr's parameters_to_ndarrays) safe for torch.from_numpy.
        tensor = torch.from_numpy(np.array(arr, copy=True))
        if tuple(tensor.shape) != tuple(target.shape):
            raise ValueError(
                f"Shape mismatch for '{key}': received {tuple(tensor.shape)}, "
                f"model has {tuple(target.shape)}"
            )
        new_state[key] = tensor.to(dtype=target.dtype)

    # strict=True: every key is present (non-float entries are the model's own
    # tensors), so nothing can be silently skipped.
    model.load_state_dict(new_state, strict=True)
