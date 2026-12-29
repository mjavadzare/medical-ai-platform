import pytest
import torch

from modules.diabetic_retinopathy.training import distill, distill_oof, oof


def test_review_override_only_changes_auxiliary_supervision():
    torch.manual_seed(10)
    x = torch.randn(30, 8)
    y = torch.arange(30) % 5
    big = torch.randn(30, 10)
    full = torch.randn(5, 30, 5)

    def fit(review, arm="uncertainty"):
        model = distill.fit(arm, 10, x, y, big, full, epochs=2, review_logits=review)
        return model(x)

    original = fit(None)
    torch.testing.assert_close(original, fit(full), rtol=0, atol=0)
    changed = fit(torch.zeros_like(full))
    assert not torch.equal(changed[1], original[1])
    assert not torch.equal(changed[0], original[0])
    with pytest.raises(ValueError):
        fit(full, "soft")
    with pytest.raises(ValueError):
        fit(full[:1])


def test_source_and_target_checks(tmp_path, monkeypatch):
    monkeypatch.setattr(oof, "CACHE", tmp_path)
    monkeypatch.setattr(oof, "OUTPUT", tmp_path)
    audit = {"split": "a"}
    x = torch.zeros(5, 2, 5)
    torch.save({"audit": audit, "logits": x}, tmp_path / "teacher.pt")
    oof.save_result(
        "folds.json", {"audit": audit, "held_logits": oof.digest(x)}, directory=tmp_path
    )
    torch.testing.assert_close(oof.restore(audit), x)
    with pytest.raises(ValueError):
        oof.restore({"split": "b"})
    torch.save({"audit": audit, "logits": x + 1}, tmp_path / "teacher.pt")
    with pytest.raises(ValueError):
        oof.restore(audit)
    key = distill_oof.key("oof_grade", 10, audit, x)
    assert key != distill_oof.key("oof_review", 10, audit, x)
    assert key != distill_oof.key("oof_grade", 10, audit, x + 1)
