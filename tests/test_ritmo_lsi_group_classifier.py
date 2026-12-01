import torch

from src.models.mamba1_multichannel import PatchMamba1MultiChannelEncoder
from src.models.ritmo_lsi_group_classifier import RITMOLSIGroupClassifier


def test_case_level_classifier_accepts_ecg2_and_ppg_segment_sequence():
    encoder = PatchMamba1MultiChannelEncoder(
        patch_size=8, d_model=16, num_layers=1, window_size=32
    )
    model = RITMOLSIGroupClassifier(encoder, n_labels=3, max_segments=2, n_heads=4)
    logits = model(torch.randn(2, 2, 2, 32))
    assert logits.shape == (2, 3)
