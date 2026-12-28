import numpy as np
import pytest
import torch

from modules.diabetic_retinopathy.evaluation.online_adaptation import (
    BATCH,
    METHODS,
    PRIOR,
    bias_step,
    mean_logits,
    stream,
    stream_order,
)


def example():
    torch.manual_seed(10)
    return (
        torch.nn.Linear(7, 5),
        torch.randn(3 * BATCH + 3, 7),
        (torch.zeros(7), torch.ones(7)),
    )


@pytest.mark.parametrize("method", METHODS)
def test_no_peeking_and_reset(method):
    head, x, stats = example()
    state = {k: v.clone() for k, v in head.state_dict().items()}
    p = stream(head, x, stats, method, None)
    changed = x.clone()
    changed[BATCH + 1 :] += 40
    q = stream(head, changed, stats, method, None)
    np.testing.assert_array_equal(p[: BATCH + 1], q[: BATCH + 1])
    np.testing.assert_array_equal(
        p[:BATCH], stream(head, x, stats, "static", None)[:BATCH]
    )
    np.testing.assert_array_equal(p, stream(head, x, stats, method, None))
    np.testing.assert_allclose(p.sum(1), 1)
    for key, value in head.state_dict().items():
        assert torch.equal(value, state[key])
    ix = stream_order(len(x), 104)
    np.testing.assert_array_equal(
        stream(head, x, stats, method, 104)[ix],
        stream(head, x[ix], stats, method, None),
    )
    if method != "static":
        assert not np.array_equal(p, stream(head, x, stats, "static", None))


def test_mean_equivalent_to_prior_feature_alignment():
    head, x, (mu, _) = example()
    result = mean_logits(head(x), head(mu))
    for n in range(0, len(x), BATCH):
        expected = head(x[n : n + BATCH] + (n * mu - x[:n].sum(0)) / (n + PRIOR))
        torch.testing.assert_close(result[n : n + BATCH], expected)
    stacked = torch.stack([head(x), head(x.flip(0))])
    torch.testing.assert_close(mean_logits(stacked, head(mu))[0], result)


def test_bias_bound_and_diversity():
    logits = torch.tensor([[10.0, 9.0, 0.0, 0.0, 0.0]]).repeat(16, 1)
    zero = torch.zeros(5)
    torch.testing.assert_close(bias_step(logits, zero, True), zero, atol=1e-6, rtol=0)
    bias = zero
    for _ in range(20):
        bias = bias_step(logits, bias, False)
        assert bias.norm() <= 1.00001
    assert bias[0] > 0 and bias[1] < 0


def test_reject_invalid_inputs():
    head, x, stats = example()
    with pytest.raises(ValueError):
        stream(head, x, stats, "unknown", 10)
    with pytest.raises(ValueError):
        stream(head, x, (stats[0], -stats[1]), "mean", 10)
