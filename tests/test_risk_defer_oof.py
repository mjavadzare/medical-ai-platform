import pytest
import torch

from modules.diabetic_retinopathy.training import risk_defer_oof as study


def test_field_and_eye_order():
    x = torch.randn(6, 2, 2, 7)
    model = study.mv.Grader(7, "joint")
    actual = study.single(model, x)
    assert actual.shape == (6, 2, 3, 5)
    for field in range(2):
        e, p = model(x[:, :, field : field + 1].repeat(1, 1, 2, 1))
        torch.testing.assert_close(
            actual[:, field], torch.cat((e, p[:, None]), 1).double().softmax(-1)
        )


def test_outer_labels_cannot_reach_student_or_teacher():
    torch.manual_seed(0)
    x = torch.randn(50, 2, 2, 5)
    b = torch.randn(50, 2, 2, 7)
    a = torch.randn(3, *x.shape)
    v = torch.randn(3, *b.shape)
    y = (torch.arange(50) % 5)[:, None].repeat(1, 2)
    ids = torch.arange(50) // 10

    def run():
        return study.predict_fold(x, a, b, v, y, ids, 0, 10, epochs=1)

    before = run()
    y[:10] = (y[:10] + 1) % 5
    a[:, :10] += 3
    after = run()
    torch.testing.assert_close(before, after, atol=0, rtol=0)
    with pytest.raises(ValueError):
        study.predict_fold(x, a, b, v, y, ids % 4, 0, 10, epochs=1)
