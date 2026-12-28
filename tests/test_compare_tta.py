import numpy as np
import torch
from sklearn.metrics import f1_score

from modules.diabetic_retinopathy.evaluation.compare_tta import (
    replay_delta,
    shuffled_draws,
)
from modules.diabetic_retinopathy.evaluation.online_adaptation import stream


def test_stream_bootstrap_is_stratified_and_shuffled():
    y = np.repeat(np.arange(5), 10)
    ix = shuffled_draws(y, 5)
    np.testing.assert_array_equal(ix, shuffled_draws(y, 5))
    for row in ix:
        np.testing.assert_array_equal(np.sort(y[row]), y)
        assert not np.array_equal(y[row], y)


def test_bootstrap_matches_separate_replays():
    torch.manual_seed(82)
    x = torch.randn(100, 7) + 1
    head = torch.nn.Linear(7, 5)
    stats = (torch.zeros(7), torch.ones(7))
    y = np.tile(np.arange(5), 20)
    idx = shuffled_draws(y, 4)
    draws = replay_delta(y, idx, head(x).double(), head(stats[0]).double())
    expected = []
    for ix in idx:
        a, b = [
            stream(head, x[ix], stats, method, None) for method in ("mean", "static")
        ]
        expected.append(
            f1_score(y[ix], a.argmax(1), average="macro")
            - f1_score(y[ix], b.argmax(1), average="macro")
        )
    np.testing.assert_allclose(draws, expected, atol=1e-12)
    assert np.ptp(draws) > 0
