import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import compare_hierarchy as study
from modules.diabetic_retinopathy.evaluation import hierarchy_metrics as hm


def test_conflicts_distinct_from_correctness():
    y = np.array([[0, 4], [3, 2], [1, 0], [4, 4]])
    e = np.array([[0, 0], [0, 3], [1, 0], [1, 2]])
    p = np.array([4, 2, 1, 2])
    stats = hm.measure(y, e, p)
    assert stats["boundary_disagreement"] == 2
    assert stats["boundary_patient_correct"] == 1
    assert stats["both_wrong_boundary"] == 1
    assert stats["patient_misses"] == 2
    assert stats["discordant_conflicts"] == 2
    losses = hm.losses(y, e, p)
    assert losses[:, 0].tolist() == [1, 1, 0, 0]


def test_same_provider_for_entire_patient_and_decoding():
    eyes = np.full((4, 2, 5), 0.025)
    eyes[:, :, 0] = 0.9
    patient = np.full((4, 5), 0.025)
    patient[:, 4] = 0.9
    a, b = (eyes, patient), (eyes[:, :, ::-1].copy(), patient[:, ::-1].copy())
    keep = np.array([True, False, True, False])
    e, p = study.route(a, b, keep, "raw")
    assert e[:, 0].tolist() == [0, 4, 0, 4] and p.tolist() == [4, 0, 4, 0]
    for decoder in ("map", "max"):
        e, p = study.route(a, b, keep, decoder)
        assert np.array_equal(e.max(1), p)
    with pytest.raises(ValueError):
        hm.priority(patient, "bad")


def test_cluster_bootstrap_recomputes_referral_at_each_draw():
    rng = np.random.default_rng(4)

    def trial():
        return (
            rng.integers(3, size=(5, 10)),
            rng.random((5, 10, 8)),
            rng.random((5, 10, 8)),
        )

    new, prior = trial(), trial()

    def manual(data, ix):
        s, a, b = data
        keep = np.stack([study.accept(v[ix]) for v in s])
        return np.where(keep[:, :, None], a[:, ix], b[:, ix]).mean(1)

    result = hm.paired(new, prior, draws=76)
    draws = np.random.default_rng(42).integers(10, size=(76, 10))
    boot = [
        (manual(new, np.sort(ix)) - manual(prior, np.sort(ix))).mean(0) for ix in draws
    ]
    delta = manual(new, np.arange(10)) - manual(prior, np.arange(10))
    for i, k in enumerate(hm.OUTCOMES):
        np.testing.assert_allclose(result[k]["per_seed"], delta[:, i], atol=1e-12)
        np.testing.assert_allclose(
            result[k]["ci95"],
            np.quantile(boot, [0.025, 0.975], axis=0)[:, i],
            atol=1e-12,
        )
    with pytest.raises(ValueError):
        hm.paired((new[0][:3], *new[1:]), prior)
