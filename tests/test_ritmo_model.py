import pytest
import torch

from src.models.ritmo_downstream import RITMOStage1Head, RITMOStage2Head


def test_stage1_output_shapes_and_padding_mask():
    model = RITMOStage1Head(d_model=16, n_heads=4, dropout=0.0)
    embeddings = torch.randn(2, 70, 16)
    mask = torch.ones(2, 70, dtype=torch.bool)
    mask[1, -3:] = False
    outputs = model(embeddings, mask)
    assert outputs["occurrence_logits"].shape == (2, 5)
    assert outputs["temporal_logits"].shape == (2, 5, 16)


def test_stage2_output_shape():
    model = RITMOStage2Head(d_model=16, n_heads=4, dropout=0.0)
    assert model(torch.randn(3, 7, 16)).shape == (3, 5)


def test_aggregator_rejects_empty_item():
    model = RITMOStage2Head(d_model=16, n_heads=4, dropout=0.0)
    with pytest.raises(ValueError, match="at least one"):
        model(torch.randn(1, 7, 16), torch.zeros(1, 7, dtype=torch.bool))
