"""Generate source-only student errors without indirect held-fold teacher leakage."""

import torch

from modules.diabetic_retinopathy.training import distill, oof
from modules.diabetic_retinopathy.training import train_multisource as multi
from modules.diabetic_retinopathy.training.train_grl import save_result

CACHE = oof.CACHE.parent / "defer"
OUTPUT = oof.OUTPUT.parent / "defer"


def cross_fit(ids, domain, y, big, small, held):
    if (
        ids.shape != y.shape
        or set(ids.tolist()) != set(range(oof.K))
        or held.shape != (len(distill.SEEDS), len(y), 5)
    ):
        raise ValueError("Unexpected folds or teacher shape")
    result = torch.full_like(held, torch.nan)
    for k in range(oof.K):
        test = ids == k
        train = ~test
        x, labels = big[train], y[train]
        heads = [
            multi.fit(x, labels, domain[train], "dro", seed).requires_grad_(False)
            for seed in multi.SEEDS
        ]
        check = torch.stack([head(big[test]) for head in heads])
        torch.testing.assert_close(check, held[:, test], rtol=0, atol=0)
        targets = torch.stack([head(x) for head in heads])
        source = small[train]
        mean = source.mean(0)
        scale = source.std(0, correction=0).clamp_min(1e-6)
        for j, seed in enumerate(distill.SEEDS):
            student = distill.fit(
                "soft", seed, (source - mean) / scale, labels, x, targets
            )
            with torch.no_grad():
                result[j, test] = student((small[test] - mean) / scale)[0]
        print("Teacher replay and students complete for fold", k + 1, flush=True)
    if not torch.isfinite(result).all():
        raise ValueError("Missing student predictions")
    return result


def key(audit, held):
    return {
        "source": audit,
        "teacher": oof.digest(held),
        "student_version": distill.VERSION,
        "student_config": distill.CONFIG,
        "arm": "soft",
    }


def restore(audit, held):
    record = torch.load(CACHE / "students.pt", map_location="cpu", weights_only=True)
    report = oof.study.read(OUTPUT / "folds.json")
    logits = record["logits"]
    if (
        report["key"] != key(audit, held)
        or record["key"] != report["key"]
        or logits.shape != held.shape
        or oof.digest(logits) != report["students"]
    ):
        raise ValueError("Stale student folds")
    return logits


def generate():
    torch.set_num_threads(1)
    audit, ids, domain, y, big, small, _ = oof.inputs()
    held = oof.restore(audit)
    logits = cross_fit(ids, domain, y, big, small, held)
    report = {"key": key(audit, held), "students": oof.digest(logits)}
    CACHE.mkdir(exist_ok=True, parents=True)
    torch.save({"key": report["key"], "logits": logits}, CACHE / "students.pt")
    save_result("folds.json", report, directory=OUTPUT)
    torch.testing.assert_close(restore(audit, held), logits, rtol=0, atol=0)


if __name__ == "__main__":
    generate()
