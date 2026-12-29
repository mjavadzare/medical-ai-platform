from functools import partial

import torch

from modules.diabetic_retinopathy.training import train_hierarchy as study


def test_penalty_weight_and_default_control():
    torch.manual_seed(42)
    x = torch.randn(20, 2, 2, 8)
    y = torch.randint(5, (20, 2))

    def run(**kwargs):
        return study.mv.fit(x, y, "joint", 10, epochs=2, **kwargs)

    control = run()
    assert study.fingerprint(control) == study.fingerprint(
        run(criterion=study.mv.objective)
    )
    outputs = control(x)
    supervised = study.mv.objective(outputs, y)
    hashes = {study.fingerprint(control)}
    for arm, (kind, weight) in study.h.ARMS.items():
        loss = partial(study.criterion, arm=arm)
        torch.testing.assert_close(
            loss(outputs, y), supervised + weight * study.h.penalty(*outputs, kind)
        )
        hashes.add(study.fingerprint(run(criterion=loss)))
    assert len(hashes) == 6


def test_training_records_match_prior_data():
    record = study.oof.study.read(study.OUTPUT / "training.json")
    assert record["audit"] == study.oof.study.read(study.data.OUTPUT / "audit.json")
    assert record["config"] == study.mv.CONFIG and record["replayed"] == 10
    assert record["arms"] == {k: list(v) for k, v in study.h.ARMS.items()}
    runs = record["runs"]
    assert set(runs) == {
        f"{encoder}_{arm}_{seed}"
        for encoder in study.data.ENCODERS
        for arm in study.h.ARMS
        for seed in study.mv.SEEDS
    }
    assert len({r["weights"] for r in runs.values()}) == 50
    assert all(
        0 <= r["supervised"] < float("inf") and 0 <= r["penalty"] < float("inf")
        for r in runs.values()
    )
