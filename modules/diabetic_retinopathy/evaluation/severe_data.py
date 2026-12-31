"""Patient-disjoint EyePACS samples from the pinned, previously unused suffix."""

import hashlib
from zipfile import ZipFile

import numpy as np
import torch

from modules.diabetic_retinopathy.evaluation import deepdrid, idrid, odir, ood_data
from modules.diabetic_retinopathy.evaluation import patient_data as previous
from modules.diabetic_retinopathy.evaluation import patient_sources as src
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training.train_grl import save_result

OUTPUT = previous.OUTPUT.parent / "severe_validation"
CACHE = previous.CACHE.parent / "severe_validation"
SITES = ("workload", "severe")
KEY = {"previous": odir.KEY, "development": 2500, "workload": 1500, "population": 17563}


def partition(rows):
    if len(rows) != KEY["population"] or len({pid for pid, _ in rows}) != len(rows):
        raise ValueError("Unexpected or repeated EyePACS IDs")
    start = KEY["development"]
    split = start + KEY["workload"]
    return rows[start:split], [(pid, y) for pid, y in rows[split:] if max(y) >= 3]


def references():
    refs = odir.references()
    peers, _ = odir.records()
    refs["odir"] = [
        idrid.fingerprints(deepdrid.rgb(im)) for _, files in peers for im in files
    ]
    return refs


def read():
    keys, labels, images = [], [], []
    digest = hashlib.sha256()
    with ZipFile(src.Archive()) as archive:
        rows = src.pairs(archive.read("trainLabels.csv"))
        for sample in partition(rows):
            for pid, y in sample:
                digest.update(f"{pid}:{y}".encode())
                labels.append(y)
                for side in src.SIDES:
                    raw = archive.read(f"resized_train/resized_train/{pid}_{side}.jpeg")
                    digest.update(hashlib.sha256(raw).digest())
                    im = deepdrid.rgb(raw)
                    keys.append(idrid.fingerprints(im))
                    images.append(np.asarray(im))
    return keys, torch.tensor(labels), images, digest.hexdigest()


def counts(y):
    return torch.bincount(y.amax(1), minlength=5).tolist()


def load(site):
    audit = oof.study.read(OUTPUT / "audit.json")
    if site not in SITES or audit["key"] != KEY:
        raise ValueError("Unexpected validation cohort")
    entry = torch.load(CACHE / (site + ".pt"), weights_only=True, map_location="cpu")
    info = audit["sites"][site]
    if (
        odir.tianjin.verify(entry) != info["hashes"]
        or counts(entry["grades"]) != info["primary"]
        or counts(entry["grades"][entry["strict"]]) != info["strict"]
    ):
        raise ValueError("Changed severe validation cache")
    return entry


@torch.no_grad()
def prepare():
    torch.set_num_threads(4)
    CACHE.mkdir(parents=True, exist_ok=True)
    print("Rebuilding prior fingerprints", flush=True)
    refs = references()
    keys, y, images, digest = read()
    print("Screening", len(keys), "images", flush=True)
    keep, strict, overlap = previous.screen(keys, 2, refs)
    audit = {"key": KEY, "sha256": digest, "overlap": overlap, "sites": {}}
    split = KEY["workload"]
    entries = {}
    for site, ids in zip(
        SITES, (np.arange(split), np.arange(split, len(y))), strict=True
    ):
        selected = ids[keep[ids]]
        entries[site] = {
            "grades": y[selected],
            "strict": torch.tensor(strict[selected]),
        }
        audit["sites"][site] = {
            "before": counts(y[ids]),
            "primary": counts(y[selected]),
            "strict": counts(y[ids[strict[ids]]]),
        }
        print(site, audit["sites"][site], flush=True)
    retained = np.stack(
        [im for im, yes in zip(images, keep.repeat(2), strict=True) if yes]
    )
    del images
    for name in previous.data.ENCODERS:
        model = ood_data.ff.Encoder(name)
        parts = []
        for offset in range(0, len(retained), 128):
            parts.append(ood_data.encode(model, retained[offset : offset + 128], name))
            if offset % 512 == 0:
                print(name, min(offset + 128, len(retained)), len(retained), flush=True)
        sizes = [2 * len(v["grades"]) for v in entries.values()]
        for site, tensor in zip(SITES, torch.cat(parts).split(sizes), strict=True):
            entries[site][name] = tensor.clone()
    for site, entry in entries.items():
        audit["sites"][site]["hashes"] = odir.tianjin.verify(entry)
        torch.save(entry, CACHE / (site + ".pt"))
    save_result("audit.json", audit, directory=OUTPUT)
    for site in SITES:
        load(site)


if __name__ == "__main__":
    prepare()
