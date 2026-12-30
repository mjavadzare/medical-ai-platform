"""Replay grade-zero gates on the same feature rows used by the five-grade system."""

import csv

import numpy as np

from modules.diabetic_retinopathy.evaluation import representation_probes as probes
from modules.diabetic_retinopathy.evaluation import risk_adaptation as risk
from modules.diabetic_retinopathy.evaluation import risk_curves as previous

GATES = ("agreement", "projected", "confidence", "severity", "source_all")
REPEATS = previous.REPEATS


def controls():
    with (previous.OUTPUT / "repeats.csv").open(encoding="utf8") as stream:
        return {
            (
                r["site"],
                r["encoder"],
                int(r["budget"]),
                int(r["repeat"]),
                r["method"],
            ): [int(r[key]) for key in ("zero_calls", "false_zeros", "severe_zeros")]
            for r in csv.DictReader(stream)
            if int(r["budget"]) in (50, 200) and int(r["budget"]) == 2 * int(r["fit"])
        }


def replay(site, cohort, fields, budget, history):
    y = cohort.y
    folds = list(probes.folds(y == 0))
    membership = np.full(len(y), -1)
    nfit = budget // 2
    out = {}
    for encoder, heads in fields.items():
        x = cohort.x[encoder]
        source = risk.heads.transfer(heads, x)
        keys = GATES if encoder == "convnextv2" else ("agreement",)
        for method in keys:
            name = method if encoder == "convnextv2" else "dino_agreement"
            out[name] = np.zeros((REPEATS, len(y)), dtype=bool)
        for r in range(REPEATS):
            for k, (train, test) in enumerate(folds):
                fit, cal, _ = previous.split(train, test, k, r, budget, nfit)
                membership[test] = k
                query = np.r_[cal, test]
                scores = risk.fit_scores(heads, x[fit], y[fit], x[query])
                decisions = risk.rules(
                    source[np.r_[fit, query]], y[np.r_[fit, cal]], scores, nfit
                )
                for method in keys:
                    name = method if encoder == "convnextv2" else "dino_agreement"
                    out[name][r, test] = decisions[method][0]
            for method in keys:
                name = method if encoder == "convnextv2" else "dino_agreement"
                mask = out[name][r]
                actual = [mask[y == 0].sum(), mask[y > 0].sum(), mask[y >= 3].sum()]
                if actual != history.pop((site, encoder, budget, r, method)):
                    raise ValueError("Changed gate decisions")
    if (membership < 0).any():
        raise ValueError("Incomplete out-of-fold decisions")
    return out, membership
