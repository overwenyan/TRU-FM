"""
src/utils/revin.py

Reversible Instance Normalization (RevIN) — Kim et al. 2022
"Reversible Instance Normalization for Accurate Time-Series Forecasting
against Distribution Shift"  https://openreview.net/forum?id=cGDAkQo1C0p

Used in MOMENT (Goswami et al., ICML 2024) to handle varying amplitudes
and distribution shift across patients/devices in ICU waveform modeling.

Key idea:
    normalize()   — z-score per (batch, channel) instance, store stats
    denormalize() — invert the normalization using stored stats

For pretraining (reconstruction):
    x_norm  = revin.normalize(x)   # before patching
    ...model forward...
    x_recon_orig = revin.denormalize(x_recon)  # after recon heads
    loss = MSE(x_recon_orig, x_orig)           # loss in original scale

For finetuning (classification):
    x_norm  = revin.normalize(x)   # normalize input only
    ...encoder forward...          # no denorm needed — output is logits

Affine=True adds learnable γ (scale) and β (shift) per channel,
applied AFTER normalization, undone BEFORE denormalization.
This lets the model learn channel-specific re-scalings.

Channel indexing matches CHANNELS_ORDER = [ECG1w, ECG2w, ECG3w, PPGw, AR1w].
"""

import torch
import torch.nn as nn


class RevIN(nn.Module):
    """
    Reversible Instance Normalization for multi-channel time series.

    Args:
        num_channels : number of distinct channel types (default 5)
        eps          : numerical stability (default 1e-5)
        affine       : if True, learn per-channel γ and β (recommended)
    """

    def __init__(self, num_channels: int = 5, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.num_channels = num_channels
        self.eps          = eps
        self.affine       = affine

        if affine:
            # γ (scale) and β (shift) — one per channel type
            self.gamma = nn.Parameter(torch.ones(1, num_channels, 1))
            self.beta  = nn.Parameter(torch.zeros(1, num_channels, 1))

        # Storage for denormalization — set during normalize(), used in denormalize()
        self._mean: torch.Tensor | None = None
        self._std:  torch.Tensor | None = None

    # ------------------------------------------------------------------
    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """
        Normalize each (batch, channel) instance independently.

        Args:
            x : (B, C, L)  — raw signal, C ≤ num_channels
        Returns:
            x_norm : (B, C, L)  — zero-mean, unit-variance per instance
        """
        # Compute per-instance stats along time axis
        self._mean = x.mean(dim=-1, keepdim=True)          # (B, C, 1)
        self._std  = x.std(dim=-1, keepdim=True) + self.eps  # (B, C, 1)

        x_norm = (x - self._mean) / self._std

        if self.affine:
            # gamma/beta are (1, num_channels, 1); slice to present C channels
            C = x.size(1)
            x_norm = x_norm * self.gamma[:, :C, :] + self.beta[:, :C, :]

        return x_norm

    # ------------------------------------------------------------------
    def denormalize(self, x_norm: torch.Tensor) -> torch.Tensor:
        """
        Invert the normalization using stats stored from the last normalize() call.

        Args:
            x_norm : (B, C, L)  — model output in normalized space
        Returns:
            x      : (B, C, L)  — restored to original amplitude/offset
        """
        if self._mean is None or self._std is None:
            raise RuntimeError("RevIN.denormalize() called before normalize()")

        if self.affine:
            C = x_norm.size(1)
            x_norm = (x_norm - self.beta[:, :C, :]) / (self.gamma[:, :C, :] + self.eps)

        return x_norm * self._std + self._mean

    # ------------------------------------------------------------------
    def extra_repr(self) -> str:
        return f"num_channels={self.num_channels}, eps={self.eps}, affine={self.affine}"

