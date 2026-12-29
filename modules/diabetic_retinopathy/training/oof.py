"""Cross-fit the supervised DINOv3 heads on grouped source rows only."""

import hashlib

import numpy as np
import sklearn
import torch
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold

from modules.diabetic_retinopathy.evaluation import compare_ood as study
from modules.diabetic_retinopathy.evaluation import ood_data
from modules.diabetic_retinopathy.training import distill
from modules.diabetic_retinopathy.training import train_multisource as multi
from modules.diabetic_retinopathy.training.multisource_data import second
from modules.diabetic_retinopathy.training.train_grl import save_result

CACHE = ood_data.CACHE / "oof"
OUTPUT = ood_data.OUTPUT.parent / "oof"
K = 5
SEED = 42


def digest(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def source_groups(aptos, keys):
    rgb, phash = zip(*keys, strict=True)
    if len(set(rgb)) != len(keys):
        raise ValueError("Duplicate secondary input")
    edges = np.array([[(a ^ b).bit_count() <= 4 for b in phash] for a in phash])
    n, labels = connected_components(edges, directed=False)
    unique, a = np.unique(aptos, return_inverse=True)
    groups = np.concatenate([a, labels + len(unique)])
    return groups, {
        "aptos_groups": len(unique),
        "idrid_groups": n,
        "idrid_edges": int(np.triu(edges, 1).sum()),
        "largest_group": int(np.bincount(groups).max()),
    }


def folds(y, domain, groups):
    strata = (2 * y + domain).numpy()
    splitter = StratifiedGroupKFold(n_splits=K, shuffle=True, random_state=SEED)
    ids = torch.full_like(y, -1)
    for k, (train, held) in enumerate(splitter.split(groups, strata, groups)):
        if (
            set(groups[train]) & set(groups[held])
            or (ids[held] != -1).any()
            or set(strata[train]) != set(range(10))
        ):
            raise ValueError("Invalid group split or missing training cell")
        ids[held] = k
    if (ids < 0).any():
        raise ValueError("Incomplete coverage")
    return ids


def inputs():
    split, heads, y, big, small, _ = study.source()
    frames, key = ood_data.partitions()
    train = frames["train"]
    extra = second()
    if (
        split != key
        or train.group_id.isna().any()
        or extra["audit"]["phash_clean_vs_aptos"]
        or extra["audit"]["exact_cross"]
        or not np.array_equal(y[: len(train)].numpy(), train.diagnosis.to_numpy())
        or not torch.equal(y[len(train) :], extra["y"])
    ):
        raise ValueError("Changed sources or cross-source matches")
    groups, audit = source_groups(train.group_id.to_numpy(), extra["keys"])
    domain = (torch.arange(len(y)) >= len(train)).long()
    ids = folds(y, domain, groups)
    x, small = big["train"], small["train"]
    full = torch.stack([h(x) for h in heads])
    audit.update(
        split=split,
        idrid=extra["audit"]["all_rgb_sha256"],
        sklearn=sklearn.__version__,
        settings=multi.SETTINGS,
        seeds=list(multi.SEEDS),
        fold_seed=SEED,
        fingerprints={
            name: digest(t)
            for name, t in {
                "y": y,
                "teacher_features": x,
                "student_features": small,
                "full_logits": full,
                "folds": ids,
            }.items()
        },
        held_counts=[
            torch.bincount((y + 5 * domain)[ids == k], minlength=10)
            .reshape(2, 5)
            .tolist()
            for k in range(K)
        ],
    )
    return audit, ids, domain, y, x, small, full


def predict(x, y, domain, ids):
    if ids.shape != y.shape or set(ids.tolist()) != set(range(K)):
        raise ValueError("Invalid fold indices")
    logits = x.new_full((len(multi.SEEDS), len(y), 5), torch.nan)
    for k in range(K):
        held = ids == k
        for j, seed in enumerate(multi.SEEDS):
            head = multi.fit(x[~held], y[~held], domain[~held], "dro", seed)
            with torch.no_grad():
                logits[j, held] = head(x[held])
        print("Finished fold", k + 1, flush=True)
    if not torch.isfinite(logits).all():
        raise ValueError("Invalid predictions")
    return logits


def restore(audit):
    data = torch.load(CACHE / "teacher.pt", weights_only=True, map_location="cpu")
    report = study.read(OUTPUT / "folds.json")
    logits = data["logits"]
    if (
        data["audit"] != audit
        or report["audit"] != audit
        or digest(logits) != report["held_logits"]
    ):
        raise ValueError("Stale out-of-fold targets")
    return logits


def generate():
    torch.set_num_threads(1)
    audit, ids, domain, y, x, _, full = inputs()
    held = predict(x, y, domain, ids)
    report = {"audit": audit, "held_logits": digest(held)}
    for name, logits in (("full", full), ("oof", held)):
        p, _, score = distill.targets(logits)
        report[name] = {
            "mean_uncertainty": score.mean().item(),
            "grade_error": (p.argmax(1) != y).double().mean().item(),
        }
    CACHE.mkdir(exist_ok=True, parents=True)
    torch.save({"audit": audit, "logits": held}, CACHE / "teacher.pt")
    save_result("folds.json", report, directory=OUTPUT)
    torch.testing.assert_close(restore(audit), held, rtol=0, atol=0)
    print(report["full"], report["oof"])


if __name__ == "__main__":
    generate()
