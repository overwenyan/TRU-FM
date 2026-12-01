"""
src/models/mamba1_jamba_multichannel.py

PatchJambaMCEncoder — Hybrid Bidirectional Mamba-1 + Self-Attention encoder
for multi-channel ICU waveform reconstruction.

Inspired by Jamba (AI21 Labs, 2024): interleaves BiMamba blocks with full
self-attention blocks at a fixed ratio. Every `attn_every_n`-th layer is a
SelfAttentionBlock; the rest are BiMambaBlocks.

Rationale:
    Pure Mamba recurrence is O(L) but lacks explicit global context within a window.
    For VT morphology detection, global shape patterns matter across the full
    1024-sample window. Attention every 4th layer adds global context cheaply:
    sequences are short (≤640 tokens = 5ch × 128 patches) so full attention
    is feasible and adds only ~25% overhead vs pure Mamba.

Drop-in compatible with PatchMamba1MultiChannelEncoder:
    - Identical __init__ signature (plus attn_every_n, n_heads)
    - Identical forward() signature and return types
    - Same CHANNELS_ORDER, N_CHANNELS, CHANNEL_LOSS_WEIGHTS exports

Layer layout (default attn_every_n=4):
    Layer index (0-based) :  0   1   2   3   4   5   6   7  ...
    Block type            : SSM SSM SSM ATT SSM SSM SSM ATT ...

Size → attention count (attn_every_n=4):
    tiny  ( 4 layers) → 1 attention block
    small ( 6 layers) → 1 attention block
    base  (12 layers) → 3 attention blocks
    large (24 layers) → 6 attention blocks
"""

import logging
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from src.models.mamba1_multichannel import (
    BiMambaBlock,
    CHANNELS_ORDER, N_CHANNELS, CHANNEL_LOSS_WEIGHTS,
)
from src.utils.revin import RevIN


logger = logging.getLogger(__name__)

# Re-export for downstream scripts that import from here
__all__ = [
    "PatchJambaMCEncoder",
    "CHANNELS_ORDER", "N_CHANNELS", "CHANNEL_LOSS_WEIGHTS",
]


# ========== SELF-ATTENTION BLOCK ==============================================

class SelfAttentionBlock(nn.Module):
    """
    Pre-norm multi-head self-attention block with FFN and residual connections.

    Bidirectional (non-causal) — appropriate for masked reconstruction.
    Uses PyTorch's native FlashAttention-2 path (available from PyTorch 2.0+
    when inputs are float16/bfloat16 and CUDA is available).

    Args:
        d_model  : hidden dimension
        n_heads  : number of attention heads (default: d_model // 64)
        dropout  : dropout rate applied to attn weights and FFN
        ffn_mult : FFN hidden dim = ffn_mult * d_model (default 4)
    """

    def __init__(self, d_model: int, n_heads: int = None,
                 dropout: float = 0.1, ffn_mult: int = 4):
        super().__init__()
        if n_heads is None:
            n_heads = max(1, d_model // 64)
        assert d_model % n_heads == 0, \
            f"d_model={d_model} must be divisible by n_heads={n_heads}"

        self.norm1 = nn.LayerNorm(d_model)
        self.attn  = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads,
            dropout=dropout, batch_first=True,
        )
        self.attn_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        ffn_dim = ffn_mult * d_model
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.ffn[0].weight)
        nn.init.zeros_(self.ffn[0].bias)
        nn.init.xavier_uniform_(self.ffn[3].weight)
        nn.init.zeros_(self.ffn[3].bias)

    def _block(self, x):
        # Self-attention sub-layer
        n = self.norm1(x)
        a, _ = self.attn(n, n, n)
        x = x + self.attn_drop(a)
        # FFN sub-layer
        x = x + self.ffn(self.norm2(x))
        return x

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (B, L, d_model)
        Returns:
            (B, L, d_model), None   — second return is None (matches BiMambaBlock API)
        """
        if self.training and x.requires_grad:
            out = checkpoint(self._block, x, use_reentrant=False)
        else:
            out = self._block(x)
        return out, None


# ========== HYBRID JAMBA ENCODER ==============================================

class PatchJambaMCEncoder(nn.Module):
    """
    Hybrid Bidirectional Mamba-1 + Self-Attention encoder for masked ICU waveform
    reconstruction. Drop-in replacement for PatchMamba1MultiChannelEncoder.

    Args:
        patch_size    : samples per patch (default 8)
        d_model       : hidden dimension
        num_layers    : total number of blocks (Mamba + Attention combined)
        dropout       : dropout rate
        window_size   : signal length in samples
        attn_every_n  : insert one SelfAttentionBlock every N layers (default 4)
        n_heads       : attention heads; None → d_model // 64
        use_revin     : apply Reversible Instance Normalization (Kim et al. 2022)
        use_moe       : use MoE fusion in BiMamba blocks (passed through)
        num_experts   : MoE experts (if use_moe)
        top_k         : MoE top-k (if use_moe)
        moe_coeff     : MoE load-balance loss weight
    """

    def __init__(self, patch_size: int = 8, d_model: int = 768, num_layers: int = 12,
                 dropout: float = 0.1, window_size: int = 1024,
                 attn_every_n: int = 4, n_heads: int = None,
                 use_revin: bool = False,
                 use_moe: bool = False, num_experts: int = 8, top_k: int = 2,
                 moe_coeff: float = 0.01):
        super().__init__()
        self.patch_size   = patch_size
        self.d_model      = d_model
        self.window_size  = window_size
        self.use_moe      = use_moe
        self.moe_coeff    = moe_coeff
        self.use_revin    = use_revin
        self.revin        = RevIN(N_CHANNELS) if use_revin else None
        num_patches       = window_size // patch_size

        if n_heads is None:
            n_heads = max(1, d_model // 64)

        # Log layer layout
        attn_positions = [i for i in range(num_layers) if (i + 1) % attn_every_n == 0]
        n_attn  = len(attn_positions)
        n_mamba = num_layers - n_attn
        logger.info(
            f"[JambaMC] d_model={d_model} layers={num_layers} "
            f"({n_mamba} BiMamba + {n_attn} Attention, attn_every_n={attn_every_n}) "
            f"n_heads={n_heads}"
        )

        # Shared embeddings — identical to Mamba1-MC
        self.patch_embed   = nn.Linear(patch_size, d_model)
        self.mask_token    = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed     = nn.Parameter(torch.zeros(1, num_patches, d_model))
        self.channel_embed = nn.Embedding(N_CHANNELS, d_model)

        # Mixed layer stack
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            if (i + 1) % attn_every_n == 0:
                self.layers.append(
                    SelfAttentionBlock(d_model, n_heads=n_heads, dropout=dropout)
                )
            else:
                self.layers.append(
                    BiMambaBlock(d_model, dropout=dropout,
                                 use_moe=use_moe, num_experts=num_experts, top_k=top_k)
                )

        self.norm = nn.LayerNorm(d_model)

        # Per-channel reconstruction heads — identical to Mamba1-MC
        self.recon_heads = nn.ModuleList([
            nn.Linear(d_model, patch_size) for _ in range(N_CHANNELS)
        ])

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)
        nn.init.xavier_uniform_(self.patch_embed.weight)
        nn.init.normal_(self.channel_embed.weight, std=0.02)
        for head in self.recon_heads:
            nn.init.xavier_uniform_(head.weight)

    def forward(self, signals: torch.Tensor, channel_ids: torch.Tensor,
                masks: torch.Tensor, channel_mask: torch.Tensor,
                return_features: bool = False):
        """
        Identical signature to PatchMamba1MultiChannelEncoder.forward().

        Args:
            signals      : (B, C_present, L)
            channel_ids  : (B, C_present)
            masks        : (B, C_present, L) bool — True = masked position
            channel_mask : (B, C_present)   bool — True = channel present
            return_features: if True, return encoder hidden states

        Returns:
            if return_features: (B, C_present * num_patches, d_model)
            else: (list of (B, L) recon tensors, lb_loss scalar)
        """
        B, C, L = signals.shape
        num_patches = L // self.patch_size

        # RevIN normalization
        if self.revin is not None:
            signals = self.revin.normalize(signals)

        # Patch embedding
        x = signals.view(B * C, num_patches, self.patch_size)
        x = self.patch_embed(x)                                   # (B*C, T, d_model)
        x = x.view(B, C, num_patches, self.d_model)

        # Mask tokens
        mask_patches = masks.view(B, C, num_patches, self.patch_size).any(dim=-1)
        mte = self.mask_token.expand(B, C, num_patches, -1).type_as(x)
        x   = torch.where(mask_patches.unsqueeze(-1).expand_as(x), mte, x)

        # Positional + channel ID embeddings
        x = x + self.pos_embed[:, :num_patches, :].unsqueeze(1)
        ch_emb = self.channel_embed(channel_ids)                  # (B, C, d_model)
        x = x + ch_emb.unsqueeze(2)

        # Flatten to token sequence: (B, C*T, d_model)
        x = x.view(B, C * num_patches, self.d_model)

        # Mixed Mamba + Attention layers
        lb_total = torch.tensor(0.0, device=x.device)
        for layer in self.layers:
            x, lb = layer(x)
            if lb is not None:
                lb_total = lb_total + lb

        out = self.norm(x)

        if return_features:
            return out

        # Per-channel reconstruction
        out = out.view(B, C, num_patches, self.d_model)
        recons = []
        for c_idx in range(C):
            ch_id     = channel_ids[0, c_idx].item()
            head      = self.recon_heads[ch_id]
            rec_patch = head(out[:, c_idx, :, :])        # (B, T, patch_size)
            recons.append(rec_patch.view(B, L))

        # RevIN denormalization
        if self.revin is not None:
            recon_stack = torch.stack(recons, dim=1)
            recon_stack = self.revin.denormalize(recon_stack)
            recons = [recon_stack[:, c] for c in range(C)]

        lb_loss = self.moe_coeff * lb_total if self.use_moe else torch.tensor(0.0, device=x.device)
        return recons, lb_loss
