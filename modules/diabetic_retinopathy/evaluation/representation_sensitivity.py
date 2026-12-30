"""Post hoc check of the Tianjin reversal at matched grade counts."""

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import representation_data as data
from modules.diabetic_retinopathy.evaluation import representation_probes as probes
from modules.diabetic_retinopathy.training.train_grl import save_result


def subset(y, counts, rng):
    return np.sort(
        np.concatenate(
            [
                rng.choice(np.flatnonzero(y == grade), size=count, replace=False)
                for grade, count in enumerate(counts)
                if count
            ]
        )
    )


def local_auc(x, y):
    return float(
        np.mean(
            [
                roc_auc_score(y[test] == 0, probes.local_scores(x, y, train, test))
                for train, test in probes.folds(y == 0)
            ]
        )
    )


def evaluate():
    _, _, targets = data.load()
    main, strict = targets["tianjin"], targets["tianjin_strict"]
    counts = np.bincount(strict.y, minlength=5)
    rng = np.random.default_rng(42)
    ix = [subset(main.y, counts, rng) for _ in range(100)]
    results = {}
    for name in data.ENCODERS:
        observed = local_auc(strict.x[name], strict.y)
        draws = np.array([local_auc(main.x[name][j], main.y[j]) for j in ix])
        results[name] = {
            "observed": observed,
            "quantiles": np.quantile(draws, [0.025, 0.5, 0.975]).tolist(),
            "at_or_below": int((draws <= observed).sum()),
        }
    save_result(
        "sensitivity.json",
        {"draws": len(ix), "counts": counts.tolist(), "local": results},
        directory=data.OUTPUT,
    )
    print(results)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        evaluate()
