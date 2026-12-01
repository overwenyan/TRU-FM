"""
src/models/downstream.py

Unified classifier head for all downstream finetuning tasks.

Single class handles binary, multilabel, and n-class classification:
    n_classes=1  — binary (Track B VTaC, Track C v22vtach)
    n_classes=8  — multilabel (Track A ICU alarms)
    n_classes=5  — multiclass (Track D PTB-XL superclasses)

Architecture (canonical, uniform across all tasks):
    mean pool over all channel tokens → LayerNorm(d_model)
                                      → Dropout(p)
                                      → Linear(d_model, n_classes)

Two-phase finetuning helpers:
    freeze_backbone()    — Phase 1: train head only
    unfreeze_backbone()  — Phase 2: train full model
    backbone_parameters() / head_parameters() — for discriminative LR
"""

import torch
import torch.nn as nn


class CNNClassifier(nn.Module):
    """
    Classifier head for CNNMultiChannelEncoder.

    CNN returns (B, d_model) directly (global avg pool already applied inside the
    encoder), so no token mean-pool is needed here.  Everything else — two-phase
    helpers, head_parameters, freeze/unfreeze — mirrors MultiChannelClassifier.
    """

    def __init__(self, backbone, d_model: int, n_classes: int = 1,
                 dropout: float = 0.1):
        super().__init__()
        self.backbone   = backbone
        self.norm       = nn.LayerNorm(d_model)
        self.dropout    = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, n_classes)
        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, signals: torch.Tensor, channel_ids: torch.Tensor,
                channel_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            signals      : (B, C_present, L)
            channel_ids  : (B, C_present)
            channel_mask : (B, C_present) bool

        Returns:
            (B, n_classes) logits, or (B,) when n_classes=1.
        """
        features = self.backbone(signals, channel_ids, channel_mask)  # (B, d_model)
        out = self.classifier(self.dropout(self.norm(features)))       # (B, n_classes)
        return out.squeeze(-1)

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = True

    def backbone_parameters(self):
        return self.backbone.parameters()

    def head_parameters(self):
        return (list(self.norm.parameters()) +
                list(self.dropout.parameters()) +
                list(self.classifier.parameters()))


class MultiChannelClassifier(nn.Module):
    """
    Classifier head for pretrained PatchMamba1MultiChannelEncoder and compatible
    multi-channel backbone families (Mamba1, Mamba2, T5, ContiFormer, CNN, iTransformer).

    Args:
        backbone   : pretrained encoder with return_features=True support
        d_model    : embedding dimension (must match backbone)
        n_classes  : output classes — 1 for binary, N for multilabel/multiclass
        dropout    : dropout rate before linear head (default 0.1;
                     use 0.3 for small binary tasks like Track B/C)
    """

    def __init__(self, backbone, d_model: int, n_classes: int = 1,
                 dropout: float = 0.1):
        super().__init__()
        self.backbone   = backbone
        self.norm       = nn.LayerNorm(d_model)
        self.dropout    = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, n_classes)
        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, signals: torch.Tensor, channel_ids: torch.Tensor,
                channel_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            signals      : (B, C, L)   — present channels, z-scored
            channel_ids  : (B, C)      — channel type indices (0–4)
            channel_mask : (B, C) bool — True = channel present

        Returns:
            (B, n_classes) raw logits, or (B,) when n_classes=1 (squeezed).
            Apply sigmoid (binary/multilabel) or softmax (multiclass) externally.
        """
        B, C, L = signals.shape
        dummy_masks = torch.zeros(B, C, L, dtype=torch.bool, device=signals.device)
        features = self.backbone(
            signals, channel_ids, dummy_masks, channel_mask,
            return_features=True
        )                                                   # (B, C*num_patches, d_model)
        pooled = self.norm(features.mean(dim=1))            # (B, d_model)
        out    = self.classifier(self.dropout(pooled))      # (B, n_classes)
        return out.squeeze(-1)                              # (B,) when n_classes=1

    # ── Two-phase helpers ──────────────────────────────────────────────────────

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False
        for p in self.head_parameters():
            p.requires_grad = True

    def unfreeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = True

    def backbone_parameters(self):
        return self.backbone.parameters()

    def head_parameters(self):
        return (list(self.norm.parameters()) +
                list(self.dropout.parameters()) +
                list(self.classifier.parameters()))


# ── Track E: P/QRS/T wave segmentation ────────────────────────────────────────

class LUDBSegmentationHead(nn.Module):
    """
    Per-patch segmentation head for 12-lead ECG wave delineation (Track E).

    Unlike MultiChannelClassifier, this head does NOT pool across tokens.
    It applies a linear projection to every patch token independently,
    producing a 4-class logit vector (bg/P/QRS/T) for each (channel, patch).

    Args:
        backbone  : pretrained PatchMamba1MultiChannelEncoder (channel_embed
                    must already be extended to 12 slots before passing here)
        d_model   : embedding dimension (must match backbone)
        n_classes : wave classes (default 4: bg/P/QRS/T)
        dropout   : dropout before per-token projection
    """

    def __init__(self, backbone, d_model: int,
                 n_classes: int = 4, dropout: float = 0.1):
        super().__init__()
        self.backbone   = backbone
        self.n_classes  = n_classes
        self.norm       = nn.LayerNorm(d_model)
        self.dropout    = nn.Dropout(dropout)
        self.head       = nn.Linear(d_model, n_classes)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, signals: torch.Tensor, channel_ids: torch.Tensor,
                channel_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            signals      : (B, C, L)   — 12-lead signals, z-scored per lead
            channel_ids  : (B, C)      — LUDB channel IDs (0..11)
            channel_mask : (B, C) bool — all True for LUDB (all channels present)

        Returns:
            logits : (B, C, num_patches, n_classes)
        """
        B, C, L = signals.shape
        num_patches = L // self.backbone.patch_size
        dummy_masks = torch.zeros(B, C, L, dtype=torch.bool, device=signals.device)

        # (B, C*num_patches, d_model)
        features = self.backbone(
            signals, channel_ids, dummy_masks, channel_mask,
            return_features=True
        )
        features = self.norm(features)                              # (B, C*P, d_model)
        features = self.dropout(features)
        logits   = self.head(features)                             # (B, C*P, n_classes)
        return logits.view(B, C, num_patches, self.n_classes)      # (B, C, P, n_classes)

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = False
        # Keep channel_embed trainable so new lead slots (3-11) can adapt
        self.backbone.channel_embed.weight.requires_grad = True
        for p in self.head_parameters():
            p.requires_grad = True

    def unfreeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = True

    def backbone_parameters(self):
        return self.backbone.parameters()

    def head_parameters(self):
        return (list(self.norm.parameters()) +
                list(self.head.parameters()))
