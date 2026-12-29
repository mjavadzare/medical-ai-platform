"""Screen complete patients and cache frozen features separately from scores."""

import hashlib

import numpy as np
import torch

from modules.diabetic_retinopathy.evaluation import deepdrid, idrid, ood_data
from modules.diabetic_retinopathy.evaluation import patient_sources as src
from modules.diabetic_retinopathy.training import multiview_data as data
from modules.diabetic_retinopathy.training import multiview_download as train
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training.train_grl import save_result

OUTPUT = data.OUTPUT.parent / "patient_external"
CACHE = data.CACHE.parent / "patient_external"
FIELDS = {"eyepacs": 1, "mfiddr": 2}
KEY = {
    "reference": deepdrid.KEY,
    "train": train.LIST_SHA,
    "eyepacs": src.TAIL_SHA,
    "sample": src.TREE_SHA,
    "revision": src.REV,
    "fields": FIELDS,
}


def references():
    refs = deepdrid.references()
    refs["deepdrid_validation"] = [
        idrid.fingerprints(data.read(src.src.LOCAL / (name + ".jpg"), blob))
        for name, _, _, _, blob in src.src.manifest()
    ]
    # Include all standard training records, even those discarded by screening.
    _, files = train.manifest()
    refs["deepdrid_train"] = [
        idrid.fingerprints(data.read(train.LOCAL / (name + ".jpg"), blob))
        for name, (_, blob) in files.items()
    ]
    return refs


def screen(keys, width, refs):
    if width not in (2, 4) or len(keys) % width:
        raise ValueError("Expected complete patients")
    ids = np.arange(len(keys)) // width
    exact, internal, counts = deepdrid.screen(keys, ids, {})
    # Internal near matches are flagged separately. They can be real paired fields.
    _, cross, other = deepdrid.screen(keys, ids, refs, include_internal=False)
    counts.update(other)
    primary = exact & cross
    strict = internal & cross
    return primary[::width], strict[::width], counts


def cohort(site, refs):
    width = 2 * FIELDS[site]
    rows = src.eyepacs() if site == "eyepacs" else src.mfiddr()
    targets, keys, images = [], [], []
    digest = hashlib.sha256()
    for labels, files in rows:
        if len(files) != width or len(labels) != 2:
            raise ValueError("Bad external record")
        targets.append(labels)
        digest.update(bytes(labels))
        for raw in files:
            digest.update(hashlib.sha256(raw).digest())
            image = deepdrid.rgb(raw)
            keys.append(idrid.fingerprints(image))
            images.append(np.asarray(image))
    y = torch.tensor(targets)
    keep, strict, counts = screen(keys, width, refs)
    report = {
        "source_sha256": digest.hexdigest(),
        "overlap": counts,
        "before": data.counts(y),
        "primary": data.counts(y[keep]),
        "strict": data.counts(y[strict]),
    }
    print(site, report["primary"], report["strict"], flush=True)
    refs[site] = keys
    return (
        report,
        torch.from_numpy(strict[keep].copy()),
        y[keep],
        np.stack(
            [im for im, ok in zip(images, np.repeat(keep, width), strict=True) if ok]
        ),
    )


def verify(entry, site):
    y, mask = entry["grades"], entry["strict"]
    n = len(y)
    if (
        y.shape != (n, 2)
        or mask.shape != (n,)
        or mask.dtype != torch.bool
        or any(
            entry[name].shape
            != (n * 2 * FIELDS[site], ood_data.ff.MODELS[name]["width"])
            for name in data.ENCODERS
        )
        or any(not torch.isfinite(t).all() for t in entry.values())
    ):
        raise ValueError("Invalid external patient tensors")
    return {k: oof.digest(v) for k, v in entry.items()}


def load(site):
    report = oof.study.read(OUTPUT / "audit.json")
    entry = torch.load(CACHE / (site + ".pt"), weights_only=True, map_location="cpu")
    meta = report["cohorts"][site]
    if (
        report["key"] != KEY
        or verify(entry, site) != meta["hashes"]
        or data.counts(entry["grades"]) != meta["primary"]
        or data.counts(entry["grades"][entry["strict"]]) != meta["strict"]
    ):
        raise ValueError("Stale external cohort")
    return entry


def prepare():
    torch.set_num_threads(4)
    CACHE.mkdir(parents=True, exist_ok=True)
    print("Auditing earlier cohorts", flush=True)
    refs = references()
    report = {"key": KEY, "cohorts": {}}
    for site in FIELDS:
        print("Screening", site, flush=True)
        meta, mask, y, images = cohort(site, refs)
        entry = {"grades": y, "strict": mask}
        for name in data.ENCODERS:
            model = ood_data.ff.Encoder(name)
            parts = []
            for i in range(0, len(images), 128):
                parts.append(ood_data.encode(model, images[i : i + 128], name))
                if i % 512 == 0 or i + 128 >= len(images):
                    print(site, name, min(i + 128, len(images)), flush=True)
            entry[name] = torch.cat(parts)
        meta["hashes"] = verify(entry, site)
        report["cohorts"][site] = meta
        torch.save(entry, CACHE / (site + ".pt"))
        del images
    save_result("audit.json", report, directory=OUTPUT)
    for site in FIELDS:
        load(site)


if __name__ == "__main__":
    prepare()
