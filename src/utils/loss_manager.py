"""
Self Supervised Learning Data Pipeline
Asutosh Ghimire; Updated 08/16/2025
asug@vt.edu | 757-761-7410

University of Maryland
STAR ORC: Shock Trauma Anesthesiology Research Lab [Dr.Hu]
"""

import math
import torch
import torch.nn.functional as F
import numpy as np
from typing import Optional, Union

class LossManager:
    
    @staticmethod
    def nt_xent_loss(x1: torch.Tensor, x2: torch.Tensor, temperature: float = 0.1) -> Optional[torch.Tensor]:
        """
        ntXent Loss. Contrastive learning task, push positives together, pull negatives apart.
        Args:
            x1(torch.Tensor): View One embedding tensor
            x2(torch.Tensor): View Two embedding tensor
            temperature(float): Hyperparameter that scales loss (1/Temp)
        Returns:
            torch.Tensor: Scalar loss tensor
        """
        if not (x1.shape == x2.shape):
            return None
        
        # Expect them to already be normalized
        x1 = F.normalize(x1, dim=1, eps=1e-8)
        x2 = F.normalize(x2, dim=1, eps=1e-8)
        B = x1.shape[0]
        Z = torch.cat([x1, x2], dim=0)
        temp = max(float(temperature), 1e-3)

        cosine_sims = torch.mm(Z, Z.T) / temp
        mask = ~torch.eye ( 2 * B, device=Z.device).bool()
        
        positive_pairs = (x1 * x2).sum(dim=1) / temp
        pos_exp = torch.exp(positive_pairs)

        sims_exp = torch.exp(cosine_sims)
        sims_exp = sims_exp.masked_select(mask).view(2 * B, -1)
        denominator = sims_exp.sum(dim=1).clamp(min=1e-20) # Clamp ensures we never / 0
        
        pos_sims = torch.cat([pos_exp, pos_exp], dim=0)
        loss = -torch.log(pos_sims / denominator) # loss per sample [B, ]
        
        return loss.mean() # Average across all samples
 
    @staticmethod
    def vicreg_loss(x1: torch.Tensor, x2: torch.Tensor, alpha: float=5, beta: float=25, theta: float=25, threshold: float = 1.0) -> Optional[torch.Tensor]:
        """
        VicReg Loss. Contrastive learning task, loss determine by Variance, Invariance, Covariance metrics 
        Loss designed around maximizing variance within feature space for embeddings, minimizing invariance across 
        two views for the same sample, and minimizing shared feature spaces within views. 
        
        Args:
            x1(torch.Tensor): View One embedding tensor
            x2(torch.Tensor): View Two embedding tensor
            alpha(float): Hyperparameter that scales Invariance Loss
            beta(float): Hyperparameter that scales Variance Loss
            theta(float): Hyperparameter that scales Co-Variance Loss
            threshold(float): Hyperparameter that sets bar for Variance Loss standard deviation consideration.
            
        Returns:
            torch.Tensor: Scalar loss tensor
        
        """
        if not (x1.shape == x2.shape):
            return None
        B = x1.shape[0]
        D = x1.shape[1]
        
        # Invariance 
        invariance_loss = F.mse_loss(x1, x2) 
        
        # Variance
        eps = 1e-4
        variance_threshold = threshold
        x1_feature_std = torch.sqrt(x1.var(dim=0) + eps) # eps needed (do not use torch.std)
        x2_feature_std = torch.sqrt(x2.var(dim=0) + eps)
        
        variance_loss = torch.mean(F.relu(variance_threshold - x1_feature_std) +
                                   F.relu(variance_threshold - x2_feature_std))
        
        # Covariance 
        x1_centered = x1 - x1.mean(dim=0, keepdim=True)
        x2_centered = x2 - x2.mean(dim=0, keepdim=True)
        
        # Keep in R: DxD -> Feature wise covariances. If x @ x.T -> sample wise covariances
        cov_x1 = torch.mm(x1_centered.T, x1_centered) / (B - 1)
        cov_x2 = torch.mm(x2_centered.T, x2_centered) / (B - 1)

        # Ignore diagonals
        not_diags = ~torch.eye(D, device=x1_centered.device).bool()
            
        cov_x1 = cov_x1.masked_select(not_diags).view(D, -1)
        cov_x2 = cov_x2.masked_select(not_diags).view(D, -1)
        
        covariance_loss = torch.mean(cov_x1**2 + cov_x2**2)
        
        total_loss = alpha * invariance_loss + beta * variance_loss + theta * covariance_loss 
        
        return total_loss

    @staticmethod
    def batch_hard_triplet_loss(embeddings: torch.Tensor, labels: torch.Tensor, margin: float=0.5) -> Optional[torch.Tensor]: 
        """
        Triplet Loss, Batch Hard. Find farthest same class label per sample emb, and closest non lable sample. Try to minimize distance from same label,
        maximize distance from closest different label embedding.
        
        Args:
            embeddings (torch.Tensor): [B, D]
            labels (torch.Tensor): [B, Class_idx]
        
        Returns:
            torch.Tensor: Scalar loss Tensor
        """
        B = embeddings.shape[0]
        embeddings = F.normalize(embeddings)
        dist_matrix = torch.cdist(embeddings, embeddings, p=2) # [B, B]
        
        labels = labels.unsqueeze(1)                # [B, 1]
        labels_eq = (labels == labels.T)            # [B, B]
        labels_eq = labels_eq.to(embeddings.device)
        
        triplet_losses = [] # B
        
        for i in range(B):
            pos_mask = labels_eq[i].clone()
            pos_mask[i] = False # Ignore Self
            neg_mask = ~labels_eq[i] # Every other value
            
            if pos_mask.sum() == 0 or neg_mask.sum() == 0:
                continue
            
            hardest_pos = dist_matrix[i][pos_mask].max() # Farthest i class
            hardest_neg = dist_matrix[i][neg_mask].min() # Closest not i class
            
            # Boundary between what defines the class basically
            triplet_loss = F.relu(hardest_pos - hardest_neg + margin)
            
            if not torch.isnan(triplet_loss):
                triplet_losses.append(triplet_loss)
            
        if len(triplet_losses) == 0: # literally no repeated classes for some reason
            return torch.tensor(0.0, device=embeddings.device)
        
        losses = torch.stack(triplet_losses) # [B]
        return losses.mean() # []
        
    @staticmethod
    def einthovens_loss(ecg1: torch.Tensor, 
                        ecg2: torch.Tensor, 
                        ecg3: torch.Tensor,
                        alpha: float = 10,
                        theta: float = 15) -> torch.Tensor:
        """
        Einthovens Loss. Einthovens principle/law -> ECG1 + ECG3 ~= ECG2
        > Minimize covariance between ECG1 ECG2, ECG3 ECG2
        > Minimize Invariance between ECG1 and ECG2, ECG3 and ECG2
        > Potentially* Maximize variance between ECG1 and ECG3
        
        Args:
            ecg1 (torch.Tensor): [B, D]
            ecg2 (torch.Tensor): [B, D]
            ecg3 (torch.Tensor): [B, D]
            alpha (float): Invariance Hyperparameter
            theta (float): Co-Variance Hyperparameter
        
        Returns:
            torch.Tensor: Scalar loss Tensor
        """
        B, D = ecg1.shape
        
        ecg1_ecg2_invariance = F.mse_loss(ecg1, ecg2)
        ecg3_ecg2_invariance = F.mse_loss(ecg3, ecg2)


        # Covariance 
        ecg1_centered = ecg1 - ecg1.mean(dim=0, keepdim=True)
        ecg2_centered = ecg2 - ecg2.mean(dim=0, keepdim=True)
        ecg3_centered = ecg3 - ecg3.mean(dim=0, keepdim=True)

        # Keep in R: DxD -> Feature wise covariances. If x @ x.T -> sample wise covariances
        cov_ecg1_ecg2 = torch.mm(ecg1_centered.T, ecg2_centered) / (B - 1)
        cov_ecg3_ecg2 = torch.mm(ecg3_centered.T, ecg2_centered) / (B - 1)

        # Ignore diagonals
        not_diags = ~torch.eye(D, device=ecg1_centered.device).bool()
            
        cov_ecg1_ecg2 = cov_ecg1_ecg2.masked_select(not_diags).view(D, -1)
        cov_ecg3_ecg2 = cov_ecg3_ecg2.masked_select(not_diags).view(D, -1)

        covariance_loss = torch.mean(cov_ecg1_ecg2**2 + cov_ecg3_ecg2**2)
        
        return alpha * (ecg1_ecg2_invariance + ecg3_ecg2_invariance) + theta * (covariance_loss)

    @staticmethod
    def logit_laplace_reconstructive(params: torch.Tensor, y: torch.Tensor, eps: float = 1e-2) -> Optional[torch.Tensor]:
        """
        Logit Laplace Loss. PPG Reconstructive loss where we predict logits for scale and loc 
        for a laplace distribution that might best fit a ppg signal for reconstruction. 
        Difficult to implement.
        Args:
            params (torch.Tensor): [B, 2, T]
            y (torch.Tensor): [B, 1, T]
            eps (float): Some epsilon to prevent explosive division.
        
        Returns:
            torch.Tensor: Scalar loss Tensor
        """
        y = y.clamp(min=eps, max=1 - eps) 
        logit_y = torch.log(y) - torch.log(1 - y) 
        
        mu = params[:, 0, :]                                 # [B, T]
        scale = params[:, 1, :].clamp(min=eps)               # [B, T]

        neg_log_likelihood = (
            torch.log(2 * scale) +
            F.softplus(-logit_y) + 
            F.softplus(logit_y) +
            torch.abs(logit_y - mu) / scale
        )
        
        return neg_log_likelihood.mean()
    
    @staticmethod
    def reconstructive_loss(pred: torch.Tensor, target: torch.Tensor) -> Optional[torch.Tensor]:
        """
        Reconstructive loss with MSE. Basically a pointwise distance calculation for the reconstructed
        and target signal. Naive in nature, but a good base to build off of.
        
        Args:
            pred (torch.Tensor): [B, 1, T]
            target (torch.Tensor): [B, 1, T]
            
        Returns:
            torch.Tensor: Scalar loss Tensor
        
        """
        final_loss = 0.5 * F.mse_loss(pred, target)
        return final_loss
        
    @staticmethod 
    def predict_modalities_loss(predictions: torch.Tensor, modality_labels: torch.Tensor):
        """
        Classification loss with BCE. 0 if absent, 1 if present for logits of size M (num mods).

        Args:
            predictions (torch.Tensor): [B, M]
            target (torch.Tensor): [B, M]
            
        Returns:
            torch.Tensor: Scalar loss Tensor
        
        """
        return F.binary_cross_entropy_with_logits(predictions, modality_labels)

    @staticmethod
    def hazard_loss_with_bce(preds: torch.Tensor, targets: torch.Tensor, masks: torch.Tensor) -> Optional[torch.Tensor]:
        """
        BCE on logits per bin for each intervention
        
        Args:
            preds (torch.Tensor): [B, K, T]  Logits predicted for models discrete hazard approximation 
            targets (torch.Tensor): [B, K, T] Targets for each discrete hazard survival
            masks (torch.Tensor): [B, K, T] Censorship mask for producing a valid hazard probability
        
        Returns:
            Loss: [0] -> Scalar loss (average across all batches [B, K])
        """
            
        per_elem = F.binary_cross_entropy_with_logits(preds, targets, reduction="none")  # [B,K,T]
        per_elem = per_elem * masks

        denom = masks.sum().clamp_min(1)              # avoid /0 when a batch has no valid bins
        return per_elem.sum() / denom
    
    @staticmethod
    def sobolev_loss(pred: torch.Tensor, target: torch.Tensor, lambda_1: float = 0.5) -> torch.Tensor:
        """
        Auxiliary Shape Loss: First Derivative (H1).
        Penalizes velocity errors. Independent of vertical shift.
        """
        # Calculate first derivative along time axis
        # We use simple diff; for higher precision, central difference could be used
        pred_grad = torch.diff(pred, dim=-1)
        target_grad = torch.diff(target, dim=-1)
        
        return F.mse_loss(pred_grad, target_grad)

    @staticmethod
    def spectral_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """
        Auxiliary Texture Loss: Log-Magnitude FFT.
        Uses Log-space to ensure high-frequency details (QRS) are weighted similarly 
        to low-frequency (T-waves).
        """
        # Real FFT
        pred_fft = torch.fft.rfft(pred, dim=-1)
        target_fft = torch.fft.rfft(target, dim=-1)
        
        # Magnitude + Log Compression
        # The eps prevents log(0)
        pred_mag = torch.log(torch.abs(pred_fft) + eps)
        target_mag = torch.log(torch.abs(target_fft) + eps)
        
        return F.l1_loss(pred_mag, target_mag)

    @staticmethod
    def combined_reconstruction_loss(pred: torch.Tensor, target: torch.Tensor, 
                                     alpha_mse: float = 1.0, 
                                     lambda_sobolev: float = 0.1, 
                                     gamma_spectral: float = 0.1) -> torch.Tensor:
        """
        The Master Loss Function.
        """
        # 1. Anchor (Time & Amplitude)
        loss_mse = LossManager.reconstructive_loss(pred, target)
        
        # 2. Shape (Sharpness)
        loss_sobolev = LossManager.sobolev_loss(pred, target)
        
        # 3. Texture (Frequencies)
        loss_spectral = LossManager.spectral_loss(pred, target)
        
        return (alpha_mse * loss_mse) + (lambda_sobolev * loss_sobolev) + (gamma_spectral * loss_spectral)
    
    @staticmethod
    def general_purpose_annealer(epoch: int, num_epochs: int,
                                 path_idx: int, num_paths: int,
                                 batch_idx: int, num_batches,
                                 parameter_start: Union[float, int], 
                                 parameter_end: Union[float, int]) -> float:
        """
        Cosine Annealer, State Agnostic. 
        
        Args:
            epoch(int): Current Epoch, num_epochs(int): Total Epochs
            path_idx(int): Current Dataset, num_paths(int): Total Datasets
            batch_idx(int): Current Batch, num_batches(int): Total Num Batches
            parameter_start(float): Hyperparam Start Value, parameter_end(float): Hyperparam End Value
        
        Returns:
            float: Hyperparameter annealed at step (epoch, path, batch)
        
        """
        total_steps = num_epochs * num_paths * num_batches
        current = epoch * (num_paths * num_batches) + path_idx * num_batches + batch_idx
        denom = max(1, total_steps - 1)   
        progress = max(0.0, min(1.0, current / denom))
        
        parameter_annealed = parameter_start + 0.5 * (parameter_end - parameter_start) * (1 - math.cos(math.pi * progress))
        return parameter_annealed
        
        
        # =========================================================================
    # NEW LOSSES — ECG Pretraining Foundation Model
    # Added: second_derivative_loss, temporal_coherence_loss,
    #        masked_patch_consistency_loss, multiscale_spectral_loss
    # Note: spectral_loss above updated to use log compression as documented.
    # =========================================================================

    @staticmethod
    def second_derivative_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Auxiliary Shape Loss: Second Derivative (H2 Sobolev).
        Penalizes acceleration errors — complements sobolev_loss (H1).
        Especially useful for sharp QRS complex reconstruction where
        the curvature (rate of change of slope) must be preserved.

        Use alongside sobolev_loss for full H1+H2 regularization:
            loss = mse + alpha * (sobolev_loss + second_derivative_loss)

        Args:
            pred   (torch.Tensor): [..., T] predicted signal
            target (torch.Tensor): [..., T] target signal

        Returns:
            torch.Tensor: Scalar loss tensor
        """
        pred_grad2   = torch.diff(pred,   n=2, dim=-1)
        target_grad2 = torch.diff(target, n=2, dim=-1)
        return F.mse_loss(pred_grad2, target_grad2)

    @staticmethod
    def temporal_coherence_loss(
        pred:   torch.Tensor,
        target: torch.Tensor,
        mask:   torch.Tensor,
        patch_size: int = 16
    ) -> torch.Tensor:
        """
        Temporal Coherence Loss.
        Penalizes discontinuities at the boundaries between masked and unmasked patches.
        ECG signals are physiologically smooth — sharp jumps at mask edges indicate
        the model is not learning continuity across the reconstruction boundary.

        Strategy: for each boundary sample (last unmasked before mask, first unmasked
        after mask), penalize |pred[t] - pred[t-1]| relative to |target[t] - target[t-1]|.

        Args:
            pred   (torch.Tensor): [B, C, L] predicted signal
            target (torch.Tensor): [B, C, L] target signal
            mask   (torch.Tensor): [B, 1, L] or [B, C, L] boolean mask (True = masked)
            patch_size (int): patch size used in masking (default 16)

        Returns:
            torch.Tensor: Scalar loss tensor
        """
        B, C, L = pred.shape

        # Expand mask to match pred shape if needed
        if mask.shape[1] == 1:
            mask_bc = mask.expand(B, C, L).bool()
        else:
            mask_bc = mask.bool()

        # Find boundary positions: where mask transitions 0->1 or 1->0
        # diff along time axis: +1 means transition unmasked->masked, -1 means masked->unmasked
        mask_float = mask_bc.float()
        transitions = torch.diff(mask_float, dim=-1)  # [B, C, L-1]

        # At boundary positions, compare pred derivative vs target derivative
        boundary_mask = (transitions != 0)  # [B, C, L-1]

        pred_diff   = torch.diff(pred,   dim=-1)  # [B, C, L-1]
        target_diff = torch.diff(target, dim=-1)  # [B, C, L-1]

        if boundary_mask.sum() == 0:
            return torch.tensor(0.0, device=pred.device)

        pred_boundary   = pred_diff[boundary_mask]
        target_boundary = target_diff[boundary_mask]

        return F.mse_loss(pred_boundary, target_boundary)

    @staticmethod
    def masked_patch_consistency_loss(
        pred:   torch.Tensor,
        target: torch.Tensor,
        mask:   torch.Tensor
    ) -> torch.Tensor:
        """
        Masked Patch Consistency Loss.
        For positions that are NOT masked (visible to the model), penalizes
        deviation of predictions from the original signal.

        Rationale: The model should be identity-preserving on visible regions —
        it sees the unmasked patches and should pass them through accurately.
        Without this, the model may distort visible regions while only optimizing
        the masked reconstruction objective.

        Args:
            pred   (torch.Tensor): [B, C, L] predicted signal
            target (torch.Tensor): [B, C, L] target signal
            mask   (torch.Tensor): [B, 1, L] boolean mask (True = masked, False = visible)

        Returns:
            torch.Tensor: Scalar loss tensor
        """
        B, C, L = pred.shape

        # Visible positions: where mask is False
        visible_mask = ~mask.view(-1).bool()  # [B*1*L] flattened

        pred_signal  = pred[:, 0:1, :]       # [B, 1, L] — use channel 0
        preds_flat   = pred_signal.permute(0, 2, 1).reshape(-1, 1)
        targets_flat = target.permute(0, 2, 1).reshape(-1, 1)

        preds_visible   = preds_flat[visible_mask]
        targets_visible = targets_flat[visible_mask]

        if preds_visible.numel() == 0:
            return torch.tensor(0.0, device=pred.device)

        return F.mse_loss(preds_visible, targets_visible)

    @staticmethod
    def multiscale_spectral_loss(
        pred:    torch.Tensor,
        target:  torch.Tensor,
        scales:  list = None,
        eps:     float = 1e-8
    ) -> torch.Tensor:
        """
        Multi-scale Spectral Loss.
        Computes log-magnitude FFT loss at multiple window sizes and averages.
        Captures both local frequency structure (QRS spikes, high freq) at small
        windows and global rhythm structure (P/T waves, low freq) at large windows.

        Improves on single-scale spectral_loss which uses the full 1024-sample FFT
        and is dominated by low-frequency components.

        Args:
            pred   (torch.Tensor): [..., T] predicted signal
            target (torch.Tensor): [..., T] target signal
            scales (list): FFT window sizes. Default: [256, 512, 1024]
            eps    (float): log stability epsilon

        Returns:
            torch.Tensor: Scalar loss tensor (mean across scales)
        """
        if scales is None:
            scales = [256, 512, 1024]

        L = pred.shape[-1]
        scale_losses = []

        for window in scales:
            if window > L:
                continue

            # Slice the center window to avoid edge artifacts
            start = (L - window) // 2
            p_win = pred[...,   start: start + window]
            t_win = target[..., start: start + window]

            p_fft = torch.fft.rfft(p_win.float(), dim=-1)
            t_fft = torch.fft.rfft(t_win.float(), dim=-1)

            # Log compression: weights high-freq (QRS) equally to low-freq (T-wave)
            p_mag = torch.log(torch.abs(p_fft) + eps)
            t_mag = torch.log(torch.abs(t_fft) + eps)

            scale_losses.append(F.l1_loss(p_mag, t_mag))

        if not scale_losses:
            return torch.tensor(0.0, device=pred.device)

        return torch.stack(scale_losses).mean()


# ── Multi-channel reconstruction loss orchestrator ────────────────────────────

def compute_multichannel_loss(recons, targets, masks, channel_ids, channel_mask,
                               loss_weights, device, loss_type='mse',
                               lambda_sobolev=0.1, gamma_spectral=0.1):
    """Weighted reconstruction loss across all present channels.

    Args:
        recons:       List[Tensor(B, L)] — one element per channel slot.
        targets:      Tensor(B, C, L)
        masks:        Tensor(B, C, L) boolean — True = masked (predict here)
        channel_ids:  Tensor(B, C) integer channel type IDs
        channel_mask: Tensor(B, C) boolean — True = channel present for that sample
        loss_weights: Tensor(N_channel_types,) per-type weight
        device:       torch.device
        loss_type:    'mse' | 'combined' | 'einthoven' | 'combined+einthoven'
                      | 'combined+h2' | 'combined+coherence'
        lambda_sobolev, gamma_spectral: weights for H1 / spectral terms

    Returns:
        Scalar loss tensor with grad.
    """
    loss_weights = loss_weights.to(device)
    total_loss   = torch.tensor(0.0, device=device, requires_grad=True)
    n_channels   = 0
    ecg_recons   = {}  # ch_type -> (B, L) for Einthoven

    for c_idx, rec in enumerate(recons):
        ch_type     = channel_ids[0, c_idx].item()
        w           = loss_weights[ch_type]
        tgt_c       = targets[:, c_idx, :]
        mask_c      = masks[:, c_idx, :]
        valid_b     = channel_mask[:, c_idx]

        if not valid_b.any() or not mask_c.any():
            continue

        preds_sel   = rec[valid_b][mask_c[valid_b]]
        targets_sel = tgt_c[valid_b][mask_c[valid_b]]

        if preds_sel.numel() == 0:
            continue

        if loss_type in ('combined', 'combined+einthoven', 'combined+h2', 'combined+coherence'):
            _mse = LossManager.reconstructive_loss(preds_sel.unsqueeze(0), targets_sel.unsqueeze(0))
            _sob = LossManager.sobolev_loss(preds_sel.unsqueeze(0), targets_sel.unsqueeze(0))
            _spc = LossManager.multiscale_spectral_loss(preds_sel.unsqueeze(0), targets_sel.unsqueeze(0))
            _h2  = LossManager.second_derivative_loss(preds_sel.unsqueeze(0), targets_sel.unsqueeze(0)) \
                   if loss_type == 'combined+h2' else torch.tensor(0.0, device=device)
            channel_loss = _mse + lambda_sobolev * _sob + gamma_spectral * _spc + 0.05 * _h2
        else:
            channel_loss = F.mse_loss(preds_sel, targets_sel)

        total_loss = total_loss + w * channel_loss
        n_channels += 1

        if ch_type in (0, 1, 2):
            ecg_recons[ch_type] = rec[valid_b]

    rec_loss = total_loss / max(n_channels, 1)

    # Einthoven auxiliary loss: ECG1 + ECG3 ≈ ECG2
    if loss_type in ('einthoven', 'combined+einthoven'):
        if all(k in ecg_recons for k in (0, 1, 2)):
            B = min(ecg_recons[0].shape[0], ecg_recons[1].shape[0], ecg_recons[2].shape[0])
            einth_loss = LossManager.einthovens_loss(
                ecg_recons[0][:B], ecg_recons[1][:B], ecg_recons[2][:B])
            rec_loss = rec_loss + 0.1 * einth_loss

    # Temporal coherence at mask boundaries
    if loss_type == 'combined+coherence' and len(recons) > 0:
        try:
            stacked = torch.stack(recons, dim=1)
            coh = LossManager.temporal_coherence_loss(
                stacked, targets[:, :len(recons), :], masks[:, :len(recons), :])
            rec_loss = rec_loss + 0.1 * coh
        except Exception:
            pass

    return rec_loss

