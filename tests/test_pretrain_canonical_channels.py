import torch

from src.data.multichannel_dataset import multichannel_collate_fn
from src.models.mamba1_multichannel import PatchMamba1MultiChannelEncoder
from src.utils.loss_manager import compute_multichannel_loss
from src.utils.pretrain_utils import compute_pretrain_metrics


def sample(ids):
    values = torch.stack([torch.full((16,), float(ch + 1)) for ch in ids])
    return values, values.clone(), torch.ones_like(values, dtype=torch.bool), torch.tensor(ids), torch.ones(len(ids), dtype=torch.bool)


def test_mixed_channel_availability_keeps_leads_in_fixed_slots():
    signals, targets, masks, ids, present = multichannel_collate_fn(
        [sample([1, 3]), sample([0, 1, 2, 3])],
        canonical_channels=["ECG1w", "ECG2w", "ECG3w", "PPGw"],
    )
    assert ids.tolist() == [[0, 1, 2, 3], [0, 1, 2, 3]]
    assert present.tolist() == [[False, True, False, True], [True, True, True, True]]
    assert torch.equal(signals[0, 1], signals[1, 1])
    assert torch.equal(signals[0, 3], signals[1, 3])
    assert not signals[0, 0].any() and not masks[0, 0].any()

    # Absent channels must not affect either the objective or per-lead metrics.
    predictions = [targets[:, slot].clone().requires_grad_() for slot in range(4)]
    with torch.no_grad():
        predictions[0][0] = 999
        predictions[2][0] = 999
    loss = compute_multichannel_loss(predictions, targets, masks, ids, present, torch.ones(5), torch.device("cpu"))
    assert loss.item() == 0
    loss.backward()
    assert predictions[0].grad[0].abs().sum().item() == 0
    assert predictions[2].grad[0].abs().sum().item() == 0
    metrics = compute_pretrain_metrics(predictions, targets, masks, ids, present)
    assert {m["name"] for m in metrics["per_channel"].values()} == {"ECG1w", "ECG2w", "ECG3w", "PPGw"}
    assert metrics["mae_mean"] == 0


def test_all_four_reconstruction_heads_receive_training_gradients():
    signals, targets, masks, ids, present = multichannel_collate_fn(
        [sample([1, 3]), sample([0, 1, 2, 3])],
        canonical_channels=["ECG1w", "ECG2w", "ECG3w", "PPGw"],
    )
    model = PatchMamba1MultiChannelEncoder(patch_size=8, d_model=16, num_layers=1, window_size=16)
    predictions, auxiliary = model(signals, ids, masks, present)
    loss = compute_multichannel_loss(predictions, targets, masks, ids, present, torch.ones(5), torch.device("cpu")) + auxiliary
    assert torch.isfinite(loss)
    loss.backward()
    for head in model.recon_heads[:4]:
        assert head.weight.grad is not None
        assert head.weight.grad.abs().sum() > 0
    assert model.recon_heads[4].weight.grad is None
