"""ECG2+PPG case-level classifier initialized from the TRU-FM encoder."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.mamba1_multichannel import PatchMamba1MultiChannelEncoder
from src.models.ritmo_downstream import TemporalSegmentAggregator


CHANNEL_IDS = {"ECG1w": 0, "ECG2w": 1, "ECG3w": 2, "PPGw": 3, "AR1w": 4}


class RITMOLSIGroupClassifier(nn.Module):
    """Encode fixed multichannel segments and predict independent LSI labels."""

    def __init__(
        self,
        encoder: PatchMamba1MultiChannelEncoder,
        *,
        n_labels: int,
        max_segments: int,
        channels: tuple[str, ...] = ("ECG2w", "PPGw"),
        n_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.channels = tuple(channels)
        unknown = set(self.channels) - set(CHANNEL_IDS)
        if not self.channels or unknown or len(set(self.channels)) != len(self.channels):
            raise ValueError(f"invalid channels: {sorted(unknown)}")
        self.aggregator = TemporalSegmentAggregator(
            encoder.d_model, max_segments=max_segments, n_heads=n_heads, dropout=dropout
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(encoder.d_model, n_labels))

    def forward(self, signals: torch.Tensor) -> torch.Tensor:
        """Return logits for signals shaped ``(B, S, C, 1024)``."""

        if signals.ndim != 4 or signals.shape[2] != len(self.channels):
            raise ValueError("signals must have shape (batch, segments, channels, samples)")
        batch, segments, channels, samples = signals.shape
        if samples != self.encoder.window_size:
            raise ValueError(f"expected {self.encoder.window_size} samples, received {samples}")
        flat = signals.reshape(batch * segments, channels, samples)
        channel_ids = torch.tensor(
            [CHANNEL_IDS[channel] for channel in self.channels], device=signals.device
        ).expand(batch * segments, -1)
        masks = torch.zeros_like(flat, dtype=torch.bool)
        channel_mask = torch.ones_like(channel_ids, dtype=torch.bool)
        features = self.encoder(flat, channel_ids, masks, channel_mask, return_features=True)
        segment_embeddings = features.mean(dim=1).view(batch, segments, -1)
        return self.head(self.aggregator(segment_embeddings))


class RITMOLSIGroupTimingClassifier(nn.Module):
    """Predict legacy-group occurrence and the earliest 15-minute event bin."""

    def __init__(
        self,
        encoder: PatchMamba1MultiChannelEncoder,
        *,
        n_labels: int,
        n_temporal_bins: int,
        max_segments: int,
        channels: tuple[str, ...] = ("ECG2w", "PPGw"),
        n_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if n_labels < 1 or n_temporal_bins < 2:
            raise ValueError("n_labels must be positive and n_temporal_bins must be at least two")
        self.encoder = encoder
        self.channels = tuple(channels)
        unknown = set(self.channels) - set(CHANNEL_IDS)
        if not self.channels or unknown or len(set(self.channels)) != len(self.channels):
            raise ValueError(f"invalid channels: {sorted(unknown)}")
        self.n_labels = n_labels
        self.n_temporal_bins = n_temporal_bins
        self.aggregator = TemporalSegmentAggregator(
            encoder.d_model, max_segments=max_segments, n_heads=n_heads, dropout=dropout
        )
        self.dropout = nn.Dropout(dropout)
        self.occurrence_head = nn.Linear(encoder.d_model, n_labels)
        self.temporal_head = nn.Linear(encoder.d_model, n_labels * n_temporal_bins)

    def forward(self, signals: torch.Tensor) -> dict[str, torch.Tensor]:
        if signals.ndim != 4 or signals.shape[2] != len(self.channels):
            raise ValueError("signals must have shape (batch, segments, channels, samples)")
        batch, segments, channels, samples = signals.shape
        if samples != self.encoder.window_size:
            raise ValueError(f"expected {self.encoder.window_size} samples, received {samples}")
        flat = signals.reshape(batch * segments, channels, samples)
        channel_ids = torch.tensor(
            [CHANNEL_IDS[channel] for channel in self.channels], device=signals.device
        ).expand(batch * segments, -1)
        masks = torch.zeros_like(flat, dtype=torch.bool)
        channel_mask = torch.ones_like(channel_ids, dtype=torch.bool)
        features = self.encoder(flat, channel_ids, masks, channel_mask, return_features=True)
        embeddings = features.mean(dim=1).view(batch, segments, -1)
        pooled = self.dropout(self.aggregator(embeddings))
        return {
            "occurrence_logits": self.occurrence_head(pooled),
            "temporal_logits": self.temporal_head(pooled).view(
                batch, self.n_labels, self.n_temporal_bins
            ),
        }
