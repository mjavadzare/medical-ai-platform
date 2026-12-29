from modules.diabetic_retinopathy.training import train_robust as study


def test_robust_training_provenance():
    root = study.banks.OUTPUT
    read = study.oof.study.read
    features = read(root / "features.json")
    training = read(root / "training.json")
    assert features == training["features"]
    assert features["audit"] == read(study.data.OUTPUT / "audit.json")
    assert features["settings"] == study.banks.SETTINGS
    assert len(set(features["images"].values())) == 3
    assert training["replayed"] == 10
    assert training["config"] == study.CONFIG
    assert len(training["runs"]) == 50
    for name in study.data.ENCODERS:
        assert set(features["features"][name]) == set(study.banks.FAMILIES)
        assert len(set(features["features"][name].values())) == 3
        rows = [
            training["runs"][f"{name}_{arm}_{seed}"]
            for arm in study.ARMS
            for seed in study.mv.SEEDS
        ]
        assert len({r["weights"] for r in rows}) == 25
        for k in ("mean", "scale"):
            assert len({r[k] for r in rows}) == 1
