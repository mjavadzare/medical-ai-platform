import pytest
import torch

from modules.diabetic_retinopathy.training import domain_teacher as teacher


def test_held_patient_labels_and_other_versions_cannot_influence_clean_logits():
    torch.manual_seed(42)
    x = torch.randn(15, 2, 2, 7)
    aug = torch.randn(3, *x.shape)
    y = torch.randint(0, 5, (len(x), 2))
    ids = torch.arange(len(y)) % 5

    def run():
        return teacher.crossfit(x, aug, y, ids, 10, epochs=1)

    z = run()
    assert z.shape == (15, 4, 3, 5)
    group = ids == 1
    y[group] = (y[group] + 1) % 5
    aug[:, group] += 5
    x[1] += 100
    changed = run()
    torch.testing.assert_close(z[6, 0], changed[6, 0], atol=0, rtol=0)
    assert not torch.equal(z[6, 1], changed[6, 1])
    assert not torch.equal(z[0], changed[0])
    with pytest.raises(ValueError):
        teacher.crossfit(x, aug, y, ids % 4, 10, epochs=1)


def test_teacher_view_order(monkeypatch):
    x = torch.arange(10.0).view(10, 1, 1, 1).expand(10, 2, 2, 1)
    aug = torch.stack([x + offset for offset in (1, 2, 3)])

    def predict(batch):
        eye = batch[:, :, 0, :].expand(-1, 2, 5)
        return eye, eye[:, 0] + 1

    monkeypatch.setattr(teacher.prior, "fit", lambda *args: predict)
    ids = torch.arange(10) % 5
    z = teacher.crossfit(x, aug, torch.zeros(10, 2), ids, 1)
    assert (z.diff(dim=1) > 0).all()
    torch.testing.assert_close(z[:, :, 0] + 1, z[:, :, 2])
