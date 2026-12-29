"""Screen complete Tianjin patients against all earlier grading cohorts."""

import hashlib

import numpy as np
import torch

from modules.diabetic_retinopathy.evaluation import deepdrid, idrid, ood_data
from modules.diabetic_retinopathy.evaluation import patient_data as prior
from modules.diabetic_retinopathy.evaluation import tianjin_source as src
from modules.diabetic_retinopathy.training import encoder_specific as study
from modules.diabetic_retinopathy.training import multiview_data as data
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training.train_grl import save_result

PATH = study.CACHE / "tianjin.pt"
KEY = {
    "revision": src.REV,
    "labels": src.LABELS,
    "manifest": src.MANIFEST,
    "prior": prior.KEY,
}


def references():
    refs = prior.references()
    audit = oof.study.read(prior.OUTPUT / "audit.json")
    for site, rows in [
        ("eyepacs", prior.src.eyepacs()),
        ("mfiddr", prior.src.mfiddr()),
    ]:
        digest = hashlib.sha256()
        refs[site] = []
        for labels, files in rows:
            digest.update(bytes(labels))
            for raw in files:
                digest.update(hashlib.sha256(raw).digest())
                refs[site].append(idrid.fingerprints(deepdrid.rgb(raw)))
        if digest.hexdigest() != audit["cohorts"][site]["source_sha256"]:
            raise ValueError("Changed prior source")
    return refs


def screen(records, refs):
    digest = hashlib.sha256()
    labels, images, keys = [], [], []
    for grades, pair in records:
        if len(pair) != 2 or len(grades) != 2:
            raise ValueError("Incomplete bilateral record")
        labels.append(grades)
        digest.update(bytes(grades))
        for path, _, sha in pair:
            raw = path.read_bytes()
            h = hashlib.sha256(raw)
            if h.hexdigest() != sha:
                raise ValueError("Unexpected image")
            digest.update(h.digest())
            image = deepdrid.rgb(raw)
            keys.append(idrid.fingerprints(image))
            images.append(np.asarray(image))
    keep, strict, counts = prior.screen(keys, 2, refs)
    y = torch.tensor(labels)
    audit = {
        "key": KEY,
        "sha256": digest.hexdigest(),
        "overlap": counts,
        "before": data.counts(y),
        "primary": data.counts(y[keep]),
        "strict": data.counts(y[strict]),
    }
    return (
        audit,
        {"grades": y[keep], "strict": torch.tensor(strict[keep])},
        np.stack(images)[keep.repeat(2)],
    )


def verify(entry):
    y, mask = entry["grades"], entry["strict"]
    if (
        y.shape != (len(y), 2)
        or y.dtype != torch.long
        or not ((y >= 0) & (y <= 4)).all()
        or mask.shape != (len(y),)
        or mask.dtype != torch.bool
        or any(
            entry[k].shape != (2 * len(y), ood_data.ff.MODELS[k]["width"])
            or not torch.isfinite(entry[k]).all()
            for k in data.ENCODERS
        )
    ):
        raise ValueError("Invalid patient tensors")
    return {k: oof.digest(v) for k, v in entry.items()}


def load():
    report = oof.study.read(study.OUTPUT / "audit.json")
    entry = torch.load(PATH, map_location="cpu", weights_only=True)
    y = entry["grades"]
    if (
        report["key"] != KEY
        or verify(entry) != report["hashes"]
        or data.counts(y) != report["primary"]
        or data.counts(y[entry["strict"]]) != report["strict"]
    ):
        raise ValueError("Stale Tianjin data")
    return entry


@torch.no_grad()
def prepare():
    torch.set_num_threads(4)
    PATH.parent.mkdir(parents=True, exist_ok=True)
    print("Rebuilding reference fingerprints", flush=True)
    refs = references()
    print("Checking pairs", flush=True)
    audit, entry, images = screen(src.records(), refs)
    print(audit["primary"], audit["strict"], flush=True)
    for name in data.ENCODERS:
        model = ood_data.ff.Encoder(name)
        parts = []
        for i in range(0, len(images), 128):
            parts.append(ood_data.encode(model, images[i : i + 128], name))
            print(name, min(i + 128, len(images)), flush=True)
        entry[name] = torch.cat(parts)
    audit["hashes"] = verify(entry)
    torch.save(entry, PATH)
    save_result("audit.json", audit, directory=study.OUTPUT)
    load()


if __name__ == "__main__":
    prepare()
