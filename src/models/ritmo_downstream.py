"""Temporal aggregation heads for RITMO LSI prediction.

The TRU-FM encoder is applied independently to each 1,024-sample ECG2/PPG
segment.  These heads consume the resulting sequence of segment embeddings.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.trufm.ritmo import N_LSI_CATEGORIES, Stage1Config, Stage2Config


class TemporalSegmentAggregator(nn.Module):
    """Order-aware aggregation of multiple TRU-FM segment embeddings."""

    def __init__(
        self,
        d_model: int,
        max_segments: int,
        n_heads: int = 4,
        n_layers: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.max_segments = max_segments
        self.position = nn.Parameter(torch.empty(max_segments, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.pool_score = nn.Linear(d_model, 1, bias=False)
        self.output_norm = nn.LayerNorm(d_model)
        nn.init.normal_(self.position, std=0.02)

    def forward(
        self,
        segment_embeddings: torch.Tensor,
        segment_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Aggregate ``(batch, segments, d_model)`` into ``(batch, d_model)``.

        ``segment_mask`` is True for a real segment and False for padding.
        """

        if segment_embeddings.ndim != 3:
            raise ValueError("segment_embeddings must have shape (B, S, D)")
        batch, segments, _ = segment_embeddings.shape
        if segments > self.max_segments:
            raise ValueError(
                f"received {segments} segments; maximum is {self.max_segments}"
            )
        if segment_mask is None:
            segment_mask = torch.ones(
                batch, segments, dtype=torch.bool, device=segment_embeddings.device
            )
        if segment_mask.shape != (batch, segments):
            raise ValueError("segment_mask must have shape (B, S)")
        if not torch.all(segment_mask.any(dim=1)):
            raise ValueError("every item must contain at least one valid segment")

        encoded = self.encoder(
            segment_embeddings + self.position[:segments].unsqueeze(0),
            src_key_padding_mask=~segment_mask,
        )
        scores = self.pool_score(encoded).squeeze(-1)
        scores = scores.masked_fill(~segment_mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=1)
        pooled = torch.sum(encoded * weights.unsqueeze(-1), dim=1)
        return self.output_norm(pooled)


class RITMOStage1Head(nn.Module):
    """First-look occurrence and 15-minute temporal-localization heads."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        n_layers: int = 1,
        dropout: float = 0.1,
        config: Stage1Config = Stage1Config(),
    ) -> None:
        super().__init__()
        self.n_temporal_bins = config.temporal_bins
        self.aggregator = TemporalSegmentAggregator(
            d_model,
            max_segments=config.encoder_segments,
            n_heads=n_heads,
            n_layers=n_layers,
            dropout=dropout,
        )
        self.dropout = nn.Dropout(dropout)
        self.occurrence_head = nn.Linear(d_model, N_LSI_CATEGORIES)
        self.temporal_head = nn.Linear(
            d_model, N_LSI_CATEGORIES * self.n_temporal_bins
        )

    def forward(
        self,
        segment_embeddings: torch.Tensor,
        segment_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        pooled = self.dropout(self.aggregator(segment_embeddings, segment_mask))
        batch = pooled.shape[0]
        return {
            "occurrence_logits": self.occurrence_head(pooled),
            "temporal_logits": self.temporal_head(pooled).view(
                batch, N_LSI_CATEGORIES, self.n_temporal_bins
            ),
        }


class RITMOStage2Head(nn.Module):
    """Continuous-alert five-label occurrence head."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        n_layers: int = 1,
        dropout: float = 0.1,
        config: Stage2Config = Stage2Config(),
    ) -> None:
        super().__init__()
        self.aggregator = TemporalSegmentAggregator(
            d_model,
            max_segments=config.encoder_segments,
            n_heads=n_heads,
            n_layers=n_layers,
            dropout=dropout,
        )
        self.dropout = nn.Dropout(dropout)
        self.occurrence_head = nn.Linear(d_model, N_LSI_CATEGORIES)

    def forward(
        self,
        segment_embeddings: torch.Tensor,
        segment_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pooled = self.dropout(self.aggregator(segment_embeddings, segment_mask))
        return self.occurrence_head(pooled)
