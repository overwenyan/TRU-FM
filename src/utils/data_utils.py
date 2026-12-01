"""Shared data utilities: patient-level dataset splitting for pretrain/finetune."""

import hashlib
import logging
import random


def patient_level_split(dataset, val_ratio=0.1, seed=42):
    """Split dataset indices by patient ID using a deterministic MD5 hash.

    Falls back to random split when patient IDs are unavailable.

    Args:
        dataset: Must expose ``_patient_ids`` list aligned with its items.
        val_ratio: Fraction of patients assigned to validation.
        seed: Controls both the hash salt and the fallback shuffle.

    Returns:
        (train_indices, val_indices): lists of integer indices.
    """
    if not hasattr(dataset, '_patient_ids') or not any(dataset._patient_ids):
        logging.warning("patient_id unavailable — falling back to random split.")
        n     = len(dataset)
        n_val = int(val_ratio * n)
        idxs  = list(range(n))
        random.seed(seed)
        random.shuffle(idxs)
        return idxs[n_val:], idxs[:n_val]

    unique_patients = list(set(dataset._patient_ids))
    val_patients    = set()
    for pid in unique_patients:
        h = int(hashlib.md5(f"{seed}:{pid}".encode()).hexdigest(), 16)
        if (h % 1000) / 1000.0 < val_ratio:
            val_patients.add(pid)

    train_indices, val_indices = [], []
    for i, pid in enumerate(dataset._patient_ids):
        (val_indices if pid in val_patients else train_indices).append(i)

    logging.info(
        f"Patient-level split: {len(unique_patients)} patients → "
        f"{len(unique_patients) - len(val_patients)} train / {len(val_patients)} val | "
        f"{len(train_indices)} train rows / {len(val_indices)} val rows"
    )
    return train_indices, val_indices
