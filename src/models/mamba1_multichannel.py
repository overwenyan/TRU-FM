"""
src/models/mamba1_multichannel.py

PatchMamba1MultiChannelEncoder — Bidirectional Mamba-1 encoder for multi-channel
ICU waveform reconstruction.

Architecture:
    1. Shared patch embed     — Linear(patch_size → d_model), shared across all channels
    2. Channel ID embedding   — nn.Embedding(N_CHANNELS, d_model), learned per channel type
    3. Shared pos embed       — learned absolute positional embeddings, shared across channels
    4. Mask token             — single learned token replacing masked patches
    5. Token concat           — all available channel tokens concatenated along sequence dim
                                (B, n_present_channels × num_patches, d_model)
    6. N × BiMambaBlock       — fwd + bwd SSM scan, optional MoE fusion layer
    7. LayerNorm
    8. Per-channel reconstruction heads — Linear(d_model → patch_size), one per channel
                                          uniform loss weight (1.0) across all channels

Missing channel handling:
    Channels absent from a parquet row simply contribute no tokens.
    Mamba's recurrence handles variable-length sequences naturally — no attention
    mask or padding required. A channel_mask bool tensor tracks which channels
    are present for loss computation.

MoE (--use_moe):
    Replaces the Linear(2*d_model → d_model) fusion projection in BiMambaBlock
    with a TopK Mixture-of-Experts layer. Each expert is a small MLP.
    Load balancing loss is returned alongside reconstruction loss.
    Default: num_experts=8, top_k=2.

Channel order (matches CHANNELS_ORDER in pretrain script):
    0: ECG1w
    1: ECG2w
    2: ECG3w
    3: PPGw
    4: AR1w
"""

import math
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from src.utils.revin import RevIN  # Kim et al. 2022

# ── SSM backend ──────────────────────────────────────────────────────────────

try:
    from mamba_ssm import Mamba as MambaKernel
    _MAMBA_SSM_AVAILABLE = True
    logging.info("[mamba1_mc] mamba-ssm CUDA kernel available — FAST backend.")
except ImportError:
    _MAMBA_SSM_AVAILABLE = False
    logging.warning("[mamba1_mc] mamba-ssm not installed — falling back to pure PyTorch scan.")

# CUDA kernels require a GPU at runtime even if the package is installed.
# Fall back to pure-PyTorch scan on CPU-only machines (e.g. login nodes, notebooks).
if _MAMBA_SSM_AVAILABLE and not torch.cuda.is_available():
    _MAMBA_SSM_AVAILABLE = False
    logging.warning("[mamba1_mc] No CUDA device — falling back to pure PyTorch scan.")

# ── Channel constants ─────────────────────────────────────────────────────────

CHANNELS_ORDER  = ['ECG1w', 'ECG2w', 'ECG3w', 'PPGw', 'AR1w']
N_CHANNELS      = len(CHANNELS_ORDER)
CHANNEL_TO_IDX  = {ch: i for i, ch in enumerate(CHANNELS_ORDER)}

# Uniform loss weights across all channels
CHANNEL_LOSS_WEIGHTS = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0])

# EMC: channel-type groups for cross-modal attention
_ECG_IDS = frozenset({0, 1, 2})   # ECG1w, ECG2w, ECG3w
_PPA_IDS = frozenset({3, 4})       # PPGw (pulsatile), AR1w (pulsatile)


# ========== SSM BACKENDS =====================================================

class _MambaSSMSlow(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16)
        self.d_state = d_state

        self.in_proj  = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d   = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv,
                                   groups=self.d_inner, padding=d_conv - 1, bias=True)
        self.x_proj   = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj  = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).expand(self.d_inner, -1)
        self.A_log    = nn.Parameter(torch.log(A))
        self.D        = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.in_proj.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)
        dt_std = self.dt_rank ** -0.5
        nn.init.uniform_(self.dt_proj.weight, -dt_std, dt_std)
        dt = torch.exp(torch.rand(self.d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def forward(self, x):
        B, L, _ = x.shape
        x_in, res = self.in_proj(x).chunk(2, dim=-1)
        x_conv = F.silu(self.conv1d(x_in.transpose(1, 2))[:, :, :L].transpose(1, 2))
        x_dbl  = self.x_proj(x_conv)
        dt, B_ssm, C_ssm = x_dbl.split([self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt    = F.softplus(self.dt_proj(dt))
        A     = -torch.exp(self.A_log)
        dA    = torch.exp(dt.unsqueeze(-1) * A)
        dB    = dt.unsqueeze(-1) * B_ssm.unsqueeze(2)
        u_exp = x_conv.unsqueeze(-1)
        h     = torch.zeros(B, self.d_inner, self.d_state, device=x.device, dtype=x.dtype)
        ys    = []
        for t in range(L):
            h = dA[:, t] * h + dB[:, t] * u_exp[:, t]
            ys.append((h * C_ssm[:, t].unsqueeze(1)).sum(-1))
        y = torch.stack(ys, dim=1) + x_conv * self.D
        return self.out_proj(y * F.silu(res))


class _MambaSSMFast(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.mamba = MambaKernel(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)

    def forward(self, x):
        return self.mamba(x)


MambaSSM = _MambaSSMFast if _MAMBA_SSM_AVAILABLE else _MambaSSMSlow


# ========== MoE LAYER =========================================================

class MoEFusion(nn.Module):
    """
    TopK Mixture-of-Experts fusion layer.
    Replaces Linear(2*d_model → d_model) in BiMambaBlock.

    Each expert is a 2-layer MLP: d_model → 4*d_model → d_model.
    Router is a Linear(d_model → num_experts) + softmax.
    Load balancing loss penalizes routing collapse.

    Args:
        d_model     : input/output dimension
        num_experts : number of expert MLPs (default 8)
        top_k       : experts activated per token (default 2)
    """

    def __init__(self, d_model: int, num_experts: int = 8, top_k: int = 2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k       = top_k
        self.in_proj     = nn.Linear(2 * d_model, d_model)

        # Router
        self.router = nn.Linear(d_model, num_experts, bias=False)

        # Experts: each is a small MLP
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, 4 * d_model),
                nn.GELU(),
                nn.Linear(4 * d_model, d_model),
            )
            for _ in range(num_experts)
        ])

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.in_proj.weight)
        nn.init.xavier_uniform_(self.router.weight)
        for expert in self.experts:
            nn.init.xavier_uniform_(expert[0].weight)
            nn.init.xavier_uniform_(expert[2].weight)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (B, T, 2*d_model) — concatenated fwd + bwd SSM outputs
        Returns:
            out:          (B, T, d_model)
            load_balance: scalar tensor — load balancing auxiliary loss
        """
        # Project to d_model first
        h = self.in_proj(x)  # (B, T, d_model)

        B, T, D = h.shape
        h_flat  = h.view(B * T, D)  # (B*T, d_model)

        # Router
        logits  = self.router(h_flat)                           # (B*T, num_experts)
        weights = F.softmax(logits, dim=-1)                     # (B*T, num_experts)
        topk_w, topk_idx = weights.topk(self.top_k, dim=-1)    # (B*T, top_k)
        topk_w  = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-8)  # renorm

        # Expert outputs
        out = torch.zeros_like(h_flat)
        for k in range(self.top_k):
            expert_ids = topk_idx[:, k]   # (B*T,)
            w          = topk_w[:, k]     # (B*T,)
            for e in range(self.num_experts):
                mask = (expert_ids == e)
                if mask.any():
                    out[mask] += w[mask].unsqueeze(-1) * self.experts[e](h_flat[mask])

        out = out.view(B, T, D)

        # Load balancing loss — encourages uniform expert utilization
        # fraction of tokens routed to each expert
        expert_counts   = torch.zeros(self.num_experts, device=x.device)
        for k in range(self.top_k):
            for e in range(self.num_experts):
                expert_counts[e] += (topk_idx[:, k] == e).float().sum()
        expert_fraction = expert_counts / (B * T * self.top_k)
        expert_prob     = weights.mean(dim=0)
        load_balance    = self.num_experts * (expert_fraction * expert_prob).sum()

        return out, load_balance


# ========== ELECTRO-MECHANICAL COUPLING BLOCK =================================

class ElectroMechanicalCoupling(nn.Module):
    """
    Cross-modal attention between ECG tokens (0-2) and pulsatile tokens (PPG/ABP, 3-4),
    gated by a learned pulse-transit-time window.

    For each ECG token at patch position t, queries attend to pulsatile keys/values at
    positions t' where |t' - t| <= w_patches.  Symmetric: PPA tokens also attend to ECG
    tokens in the same window.  A learned relative-position bias encodes the per-patient
    ECG R-peak → PPG/ABP upstroke delay.

    The window corresponds to PTT ~50-300 ms (w_patches=9 at 33 ms/patch).
    Cross-modal output is mixed back via a sigmoid gate (initialised near 0.5).

    No-op if either ECG or pulsatile tokens are absent in a sample.

    Args:
        d_model   : hidden dimension (must match encoder d_model)
        n_heads   : attention heads (default 8)
        w_patches : half-width of PTT window in patches (default 9 → ±297 ms)
        dropout   : attention dropout (default 0.0)
    """

    def __init__(self, d_model: int, n_heads: int = 8,
                 w_patches: int = 9, dropout: float = 0.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model {d_model} must be divisible by n_heads {n_heads}")
        self.n_heads  = n_heads
        self.head_dim = d_model // n_heads
        self.w        = w_patches
        self.scale    = self.head_dim ** -0.5
        W = 2 * w_patches + 1   # number of distinct relative-position offsets

        # ECG → PPA projections
        self.q_ecg  = nn.Linear(d_model, d_model, bias=False)
        self.k_ppa  = nn.Linear(d_model, d_model, bias=False)
        self.v_ppa  = nn.Linear(d_model, d_model, bias=False)
        self.out_ecg = nn.Linear(d_model, d_model, bias=False)

        # PPA → ECG projections
        self.q_ppa  = nn.Linear(d_model, d_model, bias=False)
        self.k_ecg  = nn.Linear(d_model, d_model, bias=False)
        self.v_ecg  = nn.Linear(d_model, d_model, bias=False)
        self.out_ppa = nn.Linear(d_model, d_model, bias=False)

        # Relative-position bias: offset in [-w, +w] → (W, n_heads) scalar
        # Shared across both directions — both encode the same PTT structure
        self.rel_pos_bias = nn.Parameter(torch.zeros(W, n_heads))

        # Sigmoid gates: how much cross-modal update enters the residual stream
        self.gate_ecg = nn.Linear(d_model, d_model)
        self.gate_ppa = nn.Linear(d_model, d_model)

        # Pre-norm (applied to ECG/PPA tokens separately before cross-attn)
        self.norm_ecg = nn.LayerNorm(d_model)
        self.norm_ppa = nn.LayerNorm(d_model)

        self.drop = nn.Dropout(dropout)
        self._init_weights()

    def _init_weights(self):
        for proj in (self.q_ecg, self.k_ppa, self.v_ppa, self.out_ecg,
                     self.q_ppa, self.k_ecg, self.v_ecg, self.out_ppa):
            nn.init.xavier_uniform_(proj.weight)
        for gate in (self.gate_ecg, self.gate_ppa):
            nn.init.xavier_uniform_(gate.weight)
            nn.init.zeros_(gate.bias)   # sigmoid(0) = 0.5 → moderate initial mixing

    def _cross_attn(self, q_tokens: torch.Tensor, kv_tokens: torch.Tensor,
                    q_times: torch.Tensor, k_times: torch.Tensor,
                    q_proj, k_proj, v_proj, out_proj) -> torch.Tensor:
        """
        Windowed multi-head cross-attention with PTT relative-position bias.

        q_tokens  : (B, Nq, D)
        kv_tokens : (B, Nk, D)
        q_times   : (Nq,) patch-position indices for queries
        k_times   : (Nk,) patch-position indices for keys
        Returns   : (B, Nq, D)
        """
        B, Nq, D = q_tokens.shape
        Nk = kv_tokens.shape[1]
        H, d = self.n_heads, self.head_dim
        w = self.w

        Q = q_proj(q_tokens).view(B, Nq, H, d).transpose(1, 2)    # (B, H, Nq, d)
        K = k_proj(kv_tokens).view(B, Nk, H, d).transpose(1, 2)   # (B, H, Nk, d)
        V = v_proj(kv_tokens).view(B, Nk, H, d).transpose(1, 2)   # (B, H, Nk, d)

        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # (B, H, Nq, Nk)

        # Relative lag: positive = query patch is later than key patch
        rel = q_times.unsqueeze(1) - k_times.unsqueeze(0)          # (Nq, Nk)
        in_window = rel.abs() <= w                                   # (Nq, Nk) bool mask

        # Add learned bias for in-window offsets
        bias_idx = rel.clamp(-w, w) + w                             # (Nq, Nk), values [0, 2w]
        bias = self.rel_pos_bias[bias_idx.long()]                   # (Nq, Nk, H)
        bias = bias.permute(2, 0, 1).unsqueeze(0)                   # (1, H, Nq, Nk)
        scores = scores + bias

        # Mask out-of-window positions with -inf
        scores = scores.masked_fill(
            ~in_window.unsqueeze(0).unsqueeze(0), float('-inf')
        )

        attn = torch.softmax(scores, dim=-1)
        # If an entire query row was -inf (no in-window key), softmax → NaN; zero it
        attn = torch.nan_to_num(attn, nan=0.0)
        attn = self.drop(attn)

        out = torch.matmul(attn, V)                                 # (B, H, Nq, d)
        out = out.transpose(1, 2).contiguous().view(B, Nq, D)
        return out_proj(out)

    def forward(self, x: torch.Tensor, channel_ids: torch.Tensor,
                num_patches: int) -> torch.Tensor:
        """
        x           : (B, N, D)  all tokens, channel-major layout
        channel_ids : (B, C)     channel-type index (0-4) per present channel
        num_patches : int        patches per channel
        Returns     : (B, N, D)  with cross-modal updates applied
        """
        B, N, D = x.shape

        # Classify present channels using batch[0] (invariant within a batch)
        cids = channel_ids[0].tolist()
        ecg_ci = [i for i, c in enumerate(cids) if c in _ECG_IDS]
        ppa_ci = [i for i, c in enumerate(cids) if c in _PPA_IDS]

        if not ecg_ci or not ppa_ci:
            return x   # no-op: single-modality batch

        # Build flat token indices for ECG and PPA positions
        ecg_idx = torch.tensor(
            [ci * num_patches + t for ci in ecg_ci for t in range(num_patches)],
            device=x.device
        )
        ppa_idx = torch.tensor(
            [ci * num_patches + t for ci in ppa_ci for t in range(num_patches)],
            device=x.device
        )

        # Patch-position times (0 .. num_patches-1) repeated per channel
        ecg_times = torch.tensor(
            [t for _ in ecg_ci for t in range(num_patches)], device=x.device
        )
        ppa_times = torch.tensor(
            [t for _ in ppa_ci for t in range(num_patches)], device=x.device
        )

        ecg = x[:, ecg_idx]   # (B, N_ecg, D)
        ppa = x[:, ppa_idx]   # (B, N_ppa, D)

        # Pre-norm
        ecg_n = self.norm_ecg(ecg)
        ppa_n = self.norm_ppa(ppa)

        # Bidirectional cross-attention
        delta_ecg = self._cross_attn(
            ecg_n, ppa_n, ecg_times, ppa_times,
            self.q_ecg, self.k_ppa, self.v_ppa, self.out_ecg
        )
        delta_ppa = self._cross_attn(
            ppa_n, ecg_n, ppa_times, ecg_times,
            self.q_ppa, self.k_ecg, self.v_ecg, self.out_ppa
        )

        # Gated residual (gate acts on the original, un-normed tokens)
        gate_ecg = torch.sigmoid(self.gate_ecg(ecg))   # (B, N_ecg, D)
        gate_ppa = torch.sigmoid(self.gate_ppa(ppa))   # (B, N_ppa, D)

        # Scatter updates back into the full token sequence.
        # Cast to x.dtype: AMP projections may run in bfloat16 while the SSM
        # scan accumulates in float32, causing a dtype mismatch on index-put.
        delta = torch.zeros_like(x)
        delta[:, ecg_idx] = (gate_ecg * delta_ecg).to(x.dtype)
        delta[:, ppa_idx] = (gate_ppa * delta_ppa).to(x.dtype)
        return x + delta


# ========== BIDIRECTIONAL MAMBA BLOCK =========================================

class BiMambaBlock(nn.Module):
    """
    Pre-norm bidirectional Mamba block with residual.
    Optionally uses MoE fusion instead of linear projection.
    """

    def __init__(self, d_model: int, dropout: float = 0.1,
                 use_moe: bool = False, num_experts: int = 8, top_k: int = 2):
        super().__init__()
        self.use_moe   = use_moe
        self.norm      = nn.LayerNorm(d_model)
        self.mamba_fwd = MambaSSM(d_model)
        self.mamba_bwd = MambaSSM(d_model)
        self.dropout   = nn.Dropout(dropout)

        if use_moe:
            self.fusion = MoEFusion(d_model, num_experts=num_experts, top_k=top_k)
        else:
            self.proj = nn.Linear(2 * d_model, d_model)
            nn.init.xavier_uniform_(self.proj.weight)

    def _block(self, x):
        n   = self.norm(x)
        fwd = self.mamba_fwd(n)
        bwd = torch.flip(self.mamba_bwd(torch.flip(n, dims=[1])), dims=[1])
        cat = torch.cat([fwd, bwd], dim=-1)

        if self.use_moe:
            out, lb = self.fusion(cat)
            return self.dropout(out), lb
        else:
            return self.dropout(self.proj(cat)), None

    def forward(self, x):
        if self.training and x.requires_grad:
            # gradient checkpointing — cannot use with MoE auxiliary loss tracking
            if self.use_moe:
                out, lb = self._block(x)
            else:
                def _fn(x_):
                    o, _ = self._block(x_)
                    return o
                out = checkpoint(_fn, x, use_reentrant=False)
                lb  = None
        else:
            out, lb = self._block(x)

        return x + out, lb


# ========== MULTI-CHANNEL PATCH MAMBA ENCODER ================================

class PatchMamba1MultiChannelEncoder(nn.Module):
    """
    Multi-channel Bidirectional Mamba-1 encoder for masked ICU waveform reconstruction.

    Handles variable channel availability — missing channels contribute no tokens.
    All present channel tokens are concatenated and processed jointly by BiMamba.

    Args:
        patch_size   : samples per patch (default 8)
        d_model      : hidden dimension
        num_layers   : number of BiMamba blocks
        dropout      : dropout rate
        window_size  : signal length in samples
        use_moe      : replace linear fusion with MoE in each BiMambaBlock
        num_experts  : MoE experts (used if use_moe=True)
        top_k        : MoE top-k routing (used if use_moe=True)
        moe_coeff    : weight for load balancing auxiliary loss
    """

    def __init__(self, patch_size: int = 8, d_model: int = 768, num_layers: int = 12,
                 dropout: float = 0.1, window_size: int = 1024,
                 use_moe: bool = False, num_experts: int = 8, top_k: int = 2,
                 moe_coeff: float = 0.01, use_revin: bool = False,
                 use_emc: bool = False, emc_layers: tuple = (8, 16),
                 emc_w_patches: int = 9, emc_n_heads: int = 8):
        super().__init__()
        self.patch_size  = patch_size
        self.d_model     = d_model
        self.window_size = window_size
        self.use_moe     = use_moe
        self.moe_coeff   = moe_coeff
        self.use_revin   = use_revin
        self.revin       = RevIN(N_CHANNELS) if use_revin else None
        num_patches      = window_size // patch_size

        # Shared across all channels
        self.patch_embed  = nn.Linear(patch_size, d_model)
        self.mask_token   = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed    = nn.Parameter(torch.zeros(1, num_patches, d_model))

        # Per-channel ID embedding — lets the model distinguish channel types
        self.channel_embed = nn.Embedding(N_CHANNELS, d_model)

        # BiMamba layers
        self.layers = nn.ModuleList([
            BiMambaBlock(d_model, dropout=dropout,
                         use_moe=use_moe, num_experts=num_experts, top_k=top_k)
            for _ in range(num_layers)
        ])

        # EMC blocks inserted after specified layer indices (0-based)
        self.use_emc   = use_emc
        self.emc_set   = set(emc_layers) if use_emc else set()
        self.emc_blocks = nn.ModuleDict({
            str(i): ElectroMechanicalCoupling(
                d_model=d_model, n_heads=emc_n_heads, w_patches=emc_w_patches
            )
            for i in self.emc_set
        }) if use_emc else nn.ModuleDict()

        self.norm = nn.LayerNorm(d_model)

        # Per-channel reconstruction heads (one per channel type)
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
        Args:
            signals      : (B, C_present, L) — only present channels (RevIN applied internally if use_revin=True)
            channel_ids  : (B, C_present)    — channel indices (0-4)
            masks        : (B, C_present, L) — bool, True = masked sample position
            channel_mask : (B, C_present)    — bool, True = channel is present (always True here,
                                               but kept for compatibility)
            return_features: if True, return encoder hidden states before recon heads

        Returns:
            if return_features:
                features: (B, C_present * num_patches, d_model)
            else:
                recons:   list of (B, L) tensors, one per present channel
                lb_loss:  scalar load balancing loss (0 if not use_moe)
        """
        B, C, L     = signals.shape
        num_patches = L // self.patch_size

        # RevIN: per-instance normalization (handles distribution shift across beds/patients)
        if self.revin is not None:
            signals = self.revin.normalize(signals)  # (B, C, L) — zero-mean, unit-var per instance

        # Patch embed: (B, C, L) → (B, C, num_patches, d_model)
        x = signals.view(B * C, num_patches, self.patch_size)
        x = self.patch_embed(x)                              # (B*C, num_patches, d_model)
        x = x.view(B, C, num_patches, self.d_model)

        # Apply mask tokens
        mask_patches = masks.view(B, C, num_patches, self.patch_size).any(dim=-1)  # (B, C, num_patches)
        mte = self.mask_token.expand(B, C, num_patches, -1).type_as(x)
        x   = torch.where(mask_patches.unsqueeze(-1).expand_as(x), mte, x)

        # Add positional embedding (shared across channels)
        x = x + self.pos_embed[:, :num_patches, :].unsqueeze(1)   # broadcast over C

        # Add channel ID embedding
        ch_emb = self.channel_embed(channel_ids)                   # (B, C, d_model)
        x = x + ch_emb.unsqueeze(2)                                # (B, C, num_patches, d_model)

        # Flatten channel and patch dims → single token sequence
        x = x.view(B, C * num_patches, self.d_model)               # (B, C*T, d_model)

        # BiMamba layers (+ optional EMC cross-modal blocks)
        lb_total = torch.tensor(0.0, device=x.device)
        for i, layer in enumerate(self.layers):
            x, lb = layer(x)
            if lb is not None:
                lb_total = lb_total + lb
            if i in self.emc_set:
                x = self.emc_blocks[str(i)](x, channel_ids, num_patches)

        out = self.norm(x)

        if return_features:
            return out

        # Split back into per-channel tokens
        out = out.view(B, C, num_patches, self.d_model)

        # Per-channel reconstruction
        recons = []
        for c_idx in range(C):
            ch_id     = channel_ids[0, c_idx].item()   # channel type index
            head      = self.recon_heads[ch_id]
            rec_patch = head(out[:, c_idx, :, :])       # (B, num_patches, patch_size)
            rec       = rec_patch.view(B, L)            # (B, L)
            recons.append(rec)

        # RevIN: denormalize reconstructions back to original signal scale
        # Loss will then be computed in original amplitude space (matches MOMENT protocol)
        if self.revin is not None:
            recon_stack = torch.stack(recons, dim=1)          # (B, C, L)
            recon_stack = self.revin.denormalize(recon_stack)  # (B, C, L)
            recons      = [recon_stack[:, c] for c in range(C)]

        lb_loss = self.moe_coeff * lb_total if self.use_moe else torch.tensor(0.0, device=x.device)

        return recons, lb_loss