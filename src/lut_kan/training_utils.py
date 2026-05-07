"""
Shared training utilities for classification tasks.

Provides a correct EMA norm update loop (must pass pre-norm activations,
not raw input) and a generic mini-batch training helper.
"""
from __future__ import annotations
import torch
import torch.nn as nn
from .kan_stack import LUTKANStack


@torch.no_grad()
def ema_update_norms(model: LUTKANStack, xb: torch.Tensor, alpha: float = 0.05) -> None:
    """
    Update all inter-layer norm statistics via EMA for one mini-batch.

    Must be called with the raw batch input xb (shape: N × d_in).
    Internally passes activations through each block to get the correct
    pre-norm z for each LUTInterLayerNorm.
    """
    if not model.norms:
        return
    z = xb.float()
    for i, blk in enumerate(model.blocks[:-1]):
        z = blk(z)                                        # pre-norm activations
        model.norms[i].ema_update(z, alpha=alpha,
                                   plo=model.norm_plo,
                                   phi=model.norm_phi)
        z = model.norms[i](z)                             # pass normalised forward


def freeze_norms(model: LUTKANStack) -> None:
    """Disable gradient updates on all norm parameters (recommended)."""
    for nm in model.norms:
        nm.shift.requires_grad_(False)
        nm.log_scale.requires_grad_(False)


def trainable_params(model: LUTKANStack) -> list:
    """Return only the parameters that require gradients (LUT values)."""
    return [p for p in model.parameters() if p.requires_grad]
