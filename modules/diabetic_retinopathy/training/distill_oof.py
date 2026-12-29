"""Distinguish changes in teacher grade targets from changes in review targets."""

import torch

from modules.diabetic_retinopathy.training import distill, oof

# Training loss, source of grade logits, source of review logits.
ARMS = {
    "oof_review": ("uncertainty", "full", "held"),
    "oof_grade": ("uncertainty", "held", "full"),
    "oof_both": ("uncertainty", "held", "held"),
    "oof_soft": ("soft", "held", None),
}


def key(arm, seed, audit, held):
    return (
        distill.VERSION,
        arm,
        ARMS[arm],
        seed,
        audit,
        oof.digest(held),
        distill.CONFIG,
    )


def restore(arm, seed, audit, held):
    record = torch.load(
        oof.CACHE / f"{arm}_{seed}.pt", weights_only=True, map_location="cpu"
    )
    if record["key"] != key(arm, seed, audit, held):
        raise ValueError("Stale cross-fitted student")
    model = distill.Student(len(record["mean"]))
    model.load_state_dict(record["state"])
    return model.eval(), record["mean"], record["scale"]


def train():
    torch.set_num_threads(1)
    audit, _, _, y, big, x, full = oof.inputs()
    held = oof.restore(audit)
    logits = {"full": full, "held": held}
    mean = x.mean(0)
    scale = x.std(0, correction=0).clamp_min(1e-6)
    x = (x - mean) / scale
    for arm, (loss, grade, review) in ARMS.items():
        for seed in distill.SEEDS:
            model = distill.fit(
                loss, seed, x, y, big, logits[grade], review_logits=logits.get(review)
            )
            torch.save(
                {
                    "state": model.state_dict(),
                    "mean": mean,
                    "scale": scale,
                    "key": key(arm, seed, audit, held),
                },
                oof.CACHE / f"{arm}_{seed}.pt",
            )
            loaded, _, _ = restore(arm, seed, audit, held)
            torch.testing.assert_close(model(x), loaded(x), rtol=0, atol=0)
            print(arm, seed, flush=True)


if __name__ == "__main__":
    train()
