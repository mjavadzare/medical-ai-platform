"""Score the two new cohorts without access to training or adaptation routines."""

import csv

import torch
from threadpoolctl import threadpool_limits

from modules.diabetic_retinopathy.evaluation import compare_disagreement as prior
from modules.diabetic_retinopathy.evaluation import patient_data as cohort
from modules.diabetic_retinopathy.evaluation import patient_frozen as frozen
from modules.diabetic_retinopathy.training import multiview_data as data
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training.train_grl import save_result


def subset(entry, fields, mask):
    y = entry["grades"][mask]
    raw = {
        name: entry[name].reshape(len(mask), 2 * fields, -1)[mask].flatten(0, 1)
        for name in data.ENCODERS
    }
    return raw, y


def summarize(site, entry, results, strict=False):
    fields = cohort.FIELDS[site]
    chosen = entry["strict"] if strict else torch.ones_like(entry["strict"])
    raw, y = subset(entry, fields, chosen)
    rows, samples = frozen.evaluate(raw, y, fields)
    means = prior.base.summarize(rows)
    name = site + "_strict" if strict else site
    n = len(y)
    budget = n - n * 4 // 5
    for row in rows:
        if row["dino_patients"] != {"atto": 0, "dino": n}.get(row["method"], budget):
            raise ValueError("Unmatched referral workload")
        results.append({"cohort": name, **row})
    report = {"sample": data.counts(y), "budget": budget, "means": means}
    if site == "eyepacs":
        controls = ("direct",) if strict else ("direct", "confidence", "full", "eyes")
        report["paired_patient_minus"] = prior.compare(
            samples, means, "patient", controls
        )
        print(
            name, report["paired_patient_minus"]["direct"]["patient_cost"], flush=True
        )
    return report


def evaluate():
    count = frozen.replay()
    audit = oof.study.read(cohort.OUTPUT / "audit.json")
    results = []
    cohorts = {}
    for site in cohort.FIELDS:
        entry = cohort.load(site)
        cohorts[site] = summarize(site, entry, results)
        if site == "eyepacs" and not entry["strict"].all():
            cohorts["eyepacs_strict"] = summarize(site, entry, results, True)
    save_result(
        "comparison.json",
        {
            "lock": frozen.LOCK,
            "replayed": count,
            "sources": {k: v["source_sha256"] for k, v in audit["cohorts"].items()},
            "cohorts": cohorts,
        },
        directory=cohort.OUTPUT,
    )
    with (cohort.OUTPUT / "runs.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print("Evaluated", len(results), "rows")


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        evaluate()
