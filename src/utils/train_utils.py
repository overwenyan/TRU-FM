"""Shared training utilities: logging, AMP config, pretrain checkpointing."""

import json
import logging
import sys
from pathlib import Path

import torch


def setup_logging(run_dir, log_filename='train.log'):
    """Configure file + stdout logging with Eastern-time timestamps.

    Args:
        run_dir: Path to the experiment directory (must exist or be creatable).
        log_filename: Name of the log file inside run_dir/logs/.

    Returns:
        logger: Root logging.Logger configured with file + stdout handlers.
    """
    run_dir = Path(run_dir)
    log_dir = run_dir / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / log_filename

    import datetime
    import zoneinfo

    class EasternFormatter(logging.Formatter):
        def formatTime(self, record, datefmt=None):
            dt = datetime.datetime.fromtimestamp(
                record.created, tz=zoneinfo.ZoneInfo("America/New_York"))
            return dt.strftime('%Y-%m-%d %H:%M:%S %Z')

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    if logger.hasHandlers():
        logger.handlers.clear()
    fmt = EasternFormatter('%(asctime)s - %(levelname)s - %(message)s')
    fh  = logging.FileHandler(log_file)
    fh.setFormatter(fmt)
    ch  = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


def get_amp_config():
    """Return (dtype, use_grad_scaler) for mixed-precision training."""
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16, False
    return torch.float16, True


def save_pretrain_checkpoint(ckpt_dir, model, optimizer, scheduler, scaler,
                              epoch, best_loss, epochs_without_improvement,
                              is_best=False):
    """Save latest (and optionally best) pretrain checkpoint.

    Unwraps torch.compile'd model via _orig_mod if present.
    """
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(exist_ok=True)
    raw = model._orig_mod if hasattr(model, '_orig_mod') else model
    state = {
        'epoch':                    epoch,
        'best_loss':                best_loss,
        'epochs_without_improvement': epochs_without_improvement,
        'model':     raw.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'scaler':    scaler.state_dict() if scaler is not None else None,
    }
    torch.save(state, ckpt_dir / 'latest.pth')
    with open(ckpt_dir / 'checkpoint_meta.json', 'w') as f:
        json.dump({'best_loss': best_loss, 'epoch': epoch,
                   'patience': epochs_without_improvement}, f)
    if is_best:
        torch.save(state, ckpt_dir / 'best_model.pth')


def load_pretrain_checkpoint(ckpt_path, model, optimizer, scheduler, scaler, logger):
    """Load pretrain checkpoint into model/optimizer/scheduler/scaler.

    Returns:
        (start_epoch, best_loss, epochs_without_improvement)
    """
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    state = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    raw = model._orig_mod if hasattr(model, '_orig_mod') else model
    raw.load_state_dict(state['model'])
    optimizer.load_state_dict(state['optimizer'])

    # Preserve the *current* run's schedule length (e.g. CosineAnnealingLR's
    # T_max, derived from this run's own --max_epochs), but restore actual
    # training progress (last_epoch = steps taken so far). A checkpoint saved
    # under a different --max_epochs must not silently inherit that shorter
    # (or longer) schedule -- doing so previously froze LR near zero when a
    # short smoke-test schedule's finished state was resumed into a longer
    # production run (last_epoch landed exactly at the smoke's T_max).
    current_T_max = getattr(scheduler, 'T_max', None)
    scheduler.load_state_dict(state['scheduler'])
    if current_T_max is not None and scheduler.T_max != current_T_max:
        logger.warning(
            f"Checkpoint scheduler T_max ({scheduler.T_max}) differs from this "
            f"run's T_max ({current_T_max}) -- keeping this run's schedule length "
            f"and only restoring progress (last_epoch={scheduler.last_epoch})."
        )
        scheduler.T_max = current_T_max
    if scaler is not None and state.get('scaler') is not None:
        scaler.load_state_dict(state['scaler'])
    logger.info(f"Resumed from epoch {state['epoch']} | best_loss={state['best_loss']:.6f}")
    return state['epoch'] + 1, state['best_loss'], state['epochs_without_improvement']
