import numpy as np
import pytest

from modules.diabetic_retinopathy.evaluation import severe_risk as risk


def test_simultaneous_zero_event_limit_and_discrete_boundaries():
    y = np.full(600, 3)
    report = risk.assess(y, y, y)
    assert report["passes"]
    assert report["endpoints"]["added"]["upper"] == pytest.approx(
        1 - risk.ALPHA ** (1 / 600)
    )
    for n in (1, 7, 100, 407, 408, 600, 1000):
        for p in risk.LIMITS.values():
            k = risk.maximum_errors(n, p)
            if k is None:
                assert risk.upper(0, n, risk.ALPHA) > p
            else:
                assert (
                    risk.upper(k, n, risk.ALPHA) <= p < risk.upper(k + 1, n, risk.ALPHA)
                )


def test_severe_events_are_distinct_and_no_empty_certificate():
    y = np.array([3, 4, 4, 4])
    a = np.array([0, 2, 1, 4])
    b = np.array([0, 0, 1, 4])
    assert risk.events(y, b, a) == {
        "n": 4,
        "miss": 3,
        "zero": 2,
        "added": 1,
        "removed": 0,
    }
    assert not risk.assess(y, b, a)["passes"]
    for args in ((y, a, b), (y, y, a), (a, a, a), (y[:0], a[:0], b[:0])):
        with pytest.raises(ValueError):
            risk.assess(*args)
