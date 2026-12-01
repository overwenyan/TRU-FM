"""Shared visualization utilities for pretrain reconstruction plots."""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from torch.amp import autocast

from src.utils.metrics import pearson_cc_masked, snr_masked, select_hardest_samples


def save_reconstruction_plot(viz_batch, model, epoch, run_dir, amp_dtype, device,
                              model_name='Model', color='blue'):
    """Plot ECG2w reconstructions for the hardest samples in viz_batch.

    Supports both model return conventions:
      - tuple (recons, lb_loss)  — Mamba1-MC, ContiFormer-MC
      - list  recons             — T5-MC

    Args:
        viz_batch:   Tuple of (signals, targets, masks, channel_ids, channel_mask)
                     as returned by the DataLoader.
        model:       The pretrain model (eval is called internally).
        epoch:       Current epoch number (used in title + filename).
        run_dir:     Path to experiment directory; plots saved to run_dir/plots/.
        amp_dtype:   AMP dtype (bfloat16 / float16).
        device:      torch.device.
        model_name:  Display name in the plot title (e.g. 'Mamba1-MC', 'T5-MC').
        color:       Line color for the reconstruction trace.
    """
    model.eval()
    plot_dir = run_dir / 'plots'
    plot_dir.mkdir(parents=True, exist_ok=True)

    signals, targets, masks, channel_ids, channel_mask = [x.to(device) for x in viz_batch]

    with torch.no_grad():
        with autocast(device_type='cuda', dtype=amp_dtype):
            result = model(signals, channel_ids, masks, channel_mask)
    # Auto-detect return convention
    recons = result[0] if isinstance(result, tuple) else result

    ecg2w_pos = next(
        (c for c in range(channel_ids.shape[1]) if channel_ids[0, c].item() == 1), 0
    )
    orig_np  = targets[:, ecg2w_pos, :].cpu().float().numpy()
    inp_np   = signals[:, ecg2w_pos, :].cpu().float().numpy()
    pred_np  = recons[ecg2w_pos].cpu().float().numpy()
    mask_np  = masks[:, ecg2w_pos, :].cpu().numpy()

    indices = select_hardest_samples(orig_np, mask_np, num_samples=3)
    n_plots = len(indices)
    fig, axes = plt.subplots(n_plots, 1, figsize=(15, 4 * n_plots))
    if n_plots == 1:
        axes = [axes]
    plt.suptitle(f"{model_name} ECG2w Reconstruction (Epoch {epoch})", fontsize=14)

    for i, idx in enumerate(indices):
        ax   = axes[i]
        orig = orig_np[idx]
        msig = mask_np[idx].astype(bool)
        comp = inp_np[idx].copy()
        comp[msig] = pred_np[idx][msig]

        pcc = pearson_cc_masked(pred_np[idx], orig, msig)
        mae = float(np.mean(np.abs(pred_np[idx][msig] - orig[msig]))) if msig.sum() > 0 else 0.0
        snr = snr_masked(pred_np[idx], orig, msig)
        diff = float(np.max(orig[msig]) - np.min(orig[msig])) if msig.sum() > 0 else 0.0

        ax.plot(orig, label='Original',      color='black', alpha=0.3, linestyle='--', linewidth=1)
        ax.plot(comp, label='Reconstruction', color=color,  linewidth=1.5)

        mn, mx = min(orig.min(), comp.min()), max(orig.max(), comp.max())
        span   = mx - mn
        if span < 0.5:
            ax.set_ylim((mn + mx) / 2 - 1, (mn + mx) / 2 + 1)
        else:
            ax.set_ylim(mn - span * 0.1, mx + span * 0.1)

        yb, yt = ax.get_ylim()
        ax.fill_between(range(len(msig)), yb, yt, where=msig,
                        color='#cce5ff', alpha=1.0, zorder=-1, label='Masked')
        ax.set_title(
            f"Sample {idx} | ECG2w | masked={msig.sum()} pts "
            f"| PCC={pcc:.3f} | MAE={mae:.3f} | SNR={snr:.1f}dB",
            fontsize=9
        )
        if i == 0:
            ax.legend(loc='upper right', fontsize=9)

    plt.tight_layout()
    plt.savefig(plot_dir / f'epoch_{epoch:03d}_grid.png', dpi=100)
    plt.close()
