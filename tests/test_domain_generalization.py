import pytest
import torch

from modules.diabetic_retinopathy.training.domain_generalization import (
    TRANSFORMS,
    fit_bases,
    project,
    row_basis,
)


def example():
    directions = torch.eye(24)
    y = torch.arange(5).repeat_interleave(2)
    width = torch.tensor([189, 190] * 5)
    x = directions[y + 15] + (width >= 190)[:, None] * directions[y]
    return (
        {
            "original": x,
            "background": x + directions[y + 5],
            "scale": x + directions[y + 10],
        },
        y,
        width,
    )


def test_joint_projection_removes_shifts_and_preserves_orthogonal_signal():
    train, y, width = example()
    bases = fit_bases(train, y, width)
    assert tuple(bases) == TRANSFORMS
    assert [b.size(1) for b in bases.values()] == [0, 5, 10, 15, 15]
    for x in train.values():
        torch.testing.assert_close(project(x, bases["joint"]), torch.eye(24)[y + 15])
        assert project(x, bases["identity"]) is x
    torch.testing.assert_close(
        project(train["background"], bases["views"]), train["original"]
    )
    for basis in bases.values():
        x = torch.randn(11, 24)
        z = project(x, basis)
        torch.testing.assert_close(z, project(z, basis))
        torch.testing.assert_close(z[:1], project(x[:1], basis))
    torch.testing.assert_close(bases["random"], fit_bases(train, y, width)["random"])


def test_rank_deficiency_and_invalid_inputs():
    x = torch.ones(4, 8)
    assert row_basis(x).shape == (8, 1)
    assert row_basis(x * 0).shape == (8, 0)
    train, y, width = example()
    with pytest.raises(ValueError, match="both width"):
        fit_bases(train, y, width * 0 + 190)
    train["scale"][0, 0] = torch.nan
    with pytest.raises(ValueError, match="paired"):
        fit_bases(train, y, width)
    with pytest.raises(ValueError, match="dimension"):
        project(x, torch.zeros(2, 2))
