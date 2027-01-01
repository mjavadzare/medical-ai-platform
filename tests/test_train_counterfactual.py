import pytest
import torch

from modules.diabetic_retinopathy.training import train_counterfactual as study


def test_balanced_consistency():
    y = torch.tensor([1, 0, 0, 0])
    logits = torch.zeros(4, requires_grad=True)
    shifted = torch.tensor([2.0, 0.0, 0.0, 0.0])
    loss = study.consistency(logits, shifted, y)
    assert loss.item() == pytest.approx(
        0.5 * (torch.sigmoid(shifted[0]) - 0.5).item() ** 2
    )
    loss.backward()
    assert logits.grad[0] < 0
    assert study.consistency(logits, logits, y).item() == 0
    with pytest.raises(ValueError):
        study.consistency(logits, shifted, torch.zeros(4))


def test_fit_never_uses_compound_or_test_labels():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        torch.manual_seed(7)
        bank = {
            "x": torch.rand(5, 64, 25),
            "y": torch.rand(5, 64, 4) > 0.7,
            "views": torch.rand(5, 5, 64, 25),
            "guarded": torch.rand(5, 4, 64, 25),
        }
        for arm in study.ARMS:
            net = study.fit(bank, arm, 10, 5)
            bank["views"][:, 4] = torch.rand_like(bank["views"][:, 4])
            again = study.fit(bank, arm, 10, 5)
            torch.testing.assert_close(net.state_dict(), again.state_dict())
            metrics = study.stress(net, bank)
            assert metrics["clean"]["positive_drift"] == 0
            assert metrics["compound"]["positive_drift"] > 0
    finally:
        torch.set_num_threads(threads)
