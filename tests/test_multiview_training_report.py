from modules.diabetic_retinopathy.training import multiview as mv


def test_published_source_only_heads():
    audit = mv.oof.study.read(mv.data.OUTPUT / "audit.json")
    info = audit["key"]
    assert info["nonstandard"] + info["screened_out"] + info["train"]["patients"] == 300
    assert info["screen"]["exact_rows_cross"] == 0
    assert (
        info["validation_sha256"]
        == mv.oof.study.read(mv.data.deepdrid.OUTPUT / "audit.json")["sha256"]
    )
    for part in ("train", "validation"):
        data = info[part]
        assert sum(data["eye_grades"]) == 2 * data["patients"]
        assert sum(data["patient_grades"]) == data["patients"]
    runs = mv.oof.study.read(mv.data.OUTPUT / "training.json")
    assert runs["audit"] == audit and runs["config"] == mv.CONFIG
    assert set(runs["runs"]) == {
        f"{name}_{arm}_{seed}"
        for name in mv.data.ENCODERS
        for arm in mv.ARMS
        for seed in mv.SEEDS
    }
    assert len({r["weights"] for r in runs["runs"].values()}) == 40
    assert all(0 <= r["training_loss"] < float("inf") for r in runs["runs"].values())
