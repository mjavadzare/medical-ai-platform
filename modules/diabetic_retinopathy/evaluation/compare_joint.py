"""Replay frozen referrals and stress each input path on matched photographs."""

import csv
from collections import defaultdict

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import compare_counterfactual as cf
from modules.diabetic_retinopathy.evaluation import compare_lesion as previous
from modules.diabetic_retinopathy.training import joint_fusion as model
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training import train_joint as study
from modules.diabetic_retinopathy.training.train_grl import save_result

OUTPUT = study.data.OUTPUT
PRIMARY = "joint"
CONTRASTS = {
    "vs_fusion": (PRIMARY, "fusion"),
    "vs_consistent": (PRIMARY, "consistent"),
    "consistency": (PRIMARY, "gate"),
    "gate": (PRIMARY, "equal_cf"),
    "consistency_equal": ("equal_cf", "equal"),
    "gate_unpaired": ("gate", "equal"),
}


def summarize(changes):
    # Each row is one seed, in identical patient order across all three interventions.
    result = {}
    for name, arms in changes.items():
        values = {k: np.abs(np.stack(rows)) for k, rows in arms.items()}
        result[name] = cf.drift_summary(values)
        for k, v in values.items():
            delta = (v - values["consistent"]).mean(0)
            ix = np.random.default_rng(42).integers(len(delta), size=(2000, len(delta)))
            result[name][k].update(
                vs_consistent=float(delta.mean()),
                vs_consistent_ci95=np.quantile(
                    delta[ix].mean(1), [0.025, 0.975]
                ).tolist(),
            )
    result["mean_absolute_interaction"] = {
        k: float(
            np.abs(
                np.stack(rows)
                - np.stack(changes["local"][k])
                - np.stack(changes["global"][k])
            ).mean()
        )
        for k, rows in changes["both"].items()
    }
    return result


def transfer(old, trained, nets, sample, changes, shares):
    baseline = cf.transfer(old, trained, None, defaultdict(list))

    def predict(seed, bank, raw):
        result = baseline(seed, bank, raw)
        x = bank["x"][:, :, 0, 1]
        emb = raw["dinov3"].reshape(len(x), 2, -1)
        for arm in model.ARMS:
            out = model.predict(nets[arm, seed], x.float(), emb.float())
            result[arm] = out["probability"]
            shares["clean"][arm].append(float(out["share"].mean()))
            if sample is not None:
                shares["matched_clean"][arm].append(
                    float(out["share"][sample["index"].numpy()].mean())
                )
        if sample is None:
            return result
        ix = sample["index"]
        dx, de = sample["local"], sample["global"]
        for mode, a, b in (
            ("local", dx, emb[ix]),
            ("global", x[ix], de),
            ("both", dx, de),
        ):
            for arm in ("fusion", "consistent", *model.ARMS):
                if arm in model.ARMS:
                    out = model.predict(nets[arm, seed], a.float(), b.float())
                    shifted = out["probability"]
                    shares[mode][arm].append(float(out["share"].mean()))
                else:
                    learned = old[seed] if arm == "fusion" else trained[arm, seed]
                    shifted = cf.scores(learned, a, b)
                changes[mode][arm].append(shifted - result[arm][ix.numpy()])
        return result

    return predict


@torch.no_grad()
def evaluate():
    joint, nets = study.load()
    current, trained = cf.study.load()
    selection, old = cf.study.old.load()
    cutoff = selection["arms"]["fusion"]["constrained"]["selected"]["threshold"]
    if cutoff != 0.35:
        raise ValueError("Changed fusion cutoff")
    training, models = previous.study.load()
    for report in (selection, current, joint):
        training["arms"].update(report["arms"])
    policy = previous.study.archived()
    with (previous.prev.OUTPUT / "runs.csv").open(encoding="utf8") as f:
        history = {
            (r["site"], int(r["seed"]), r["method"]): r for r in csv.DictReader(f)
        }
    archived = oof.study.read(cf.OUTPUT / "comparison.json")["sites"]
    records = []
    sites = {}
    for raw, batch in previous.frozen.frozen_batches(("joint",)):
        site = batch[0]
        sample = None if site.endswith("_strict") else study.data.load(site)
        changes = defaultdict(lambda: defaultdict(list))
        shares = defaultdict(lambda: defaultdict(list))
        r = previous.assess(
            raw,
            batch,
            policy,
            models,
            training,
            history,
            records,
            additional=transfer(old, trained, nets, sample, changes, shares),
            primary=PRIMARY,
            contrasts=CONTRASTS,
            pair_reference="fusion",
            shared_cutoffs=dict.fromkeys((*cf.study.ARMS, *model.ARMS), cutoff),
        )
        for k, v in archived[site]["methods"].items():
            if v != r["methods"][k]:
                raise ValueError("Changed historical outcomes")
        if changes:
            r["compound"] = summarize(changes)
            for arm in ("fusion", "consistent"):
                np.testing.assert_allclose(
                    r["compound"]["local"][arm]["mae"],
                    archived[site]["compound"][arm]["mae"],
                    atol=1e-10,
                )
        r["global_share"] = {
            mode: {k: float(np.mean(v)) for k, v in rows.items()}
            for mode, rows in shares.items()
        }
        sites[site] = r
        print(site, "verified", flush=True)
    save_result(
        "comparison.json",
        {
            "primary": PRIMARY,
            "shared_cutoff": cutoff,
            "draws": previous.prev.DRAWS,
            "sites": sites,
            "cross_site": all(sites[k]["promising"] for k in previous.frozen.SOURCES),
        },
        directory=OUTPUT,
    )
    with (OUTPUT / "runs.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=1, user_api="blas"):
        evaluate()
