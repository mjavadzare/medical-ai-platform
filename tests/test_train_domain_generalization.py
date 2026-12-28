import pytest
import torch

from modules.diabetic_retinopathy.training.train_domain_generalization import (
    CONTROLS,
    RECIPES,
    design,
    fit,
    restore,
    spec,
)


def test_design_has_matched_controls():
    experiments = list(design())
    assert len({d[0] for d in experiments}) == len(experiments) == 20
    assert set(CONTROLS) < {d[0] for d in experiments if d[2] == "identity"}


@pytest.mark.parametrize("recipe", RECIPES)
def test_matched_head_and_checkpoint(recipe, tmp_path):
    y = torch.arange(5).repeat(2)
    width = torch.tensor([180] * 5 + [210] * 5)
    x = torch.eye(10)
    head = fit(x, y, width, recipe, 10, epochs=2)
    torch.testing.assert_close(head(x), fit(x, y, width, recipe, 10, epochs=2)(x))
    config = spec({}, "resnet50", "width", recipe)
    basis = x[:, :3]
    path = tmp_path / "head.pt"
    torch.save(
        {"spec": config, "seed": 10, "basis": basis, "head": head.state_dict()}, path
    )
    torch.testing.assert_close(restore(path, config, 10, basis)(x), head(x))
    with pytest.raises(ValueError, match="Mismatched"):
        restore(path, config, 10, x[:, 1:4])
    with pytest.raises(ValueError, match="Mismatched"):
        restore(path, config, 20, basis)
