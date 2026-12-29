"""Audit prior overlap and extract frozen features without fitting on DeepDRiD."""

import hashlib
from io import BytesIO

import numpy as np
import pandas as pd
import torch
from PIL import Image

from modules.diabetic_retinopathy.evaluation import deepdrid_download as source
from modules.diabetic_retinopathy.evaluation import idrid, ood_data
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training.train_grl import save_result

OUTPUT = ood_data.ROOT / "reports/independent"
CACHE = ood_data.WORK / "independent"
KEY = {
    "revision": source.REV,
    "manifest": source.CSV_SHA,
    "inventory": source.LIST_SHA,
    "resize": idrid.RESIZE,
    "preprocessing": ood_data.PREPROCESSING,
    "timm": ood_data.ff.TIMM,
    "encoders": {k: ood_data.ff.MODELS[k] for k in ood_data.ENCODERS},
}


def rgb(raw):
    with Image.open(BytesIO(raw)) as im:
        return Image.fromarray(ood_data.resize(im))


def references():
    frame = pd.read_csv(
        idrid.METADATA, usecols=["phash", "rgb_sha256"], dtype={"phash": str}
    )
    refs = {
        "aptos": list(
            zip(frame.rgb_sha256, [int(h, 16) for h in frame.phash], strict=True)
        )
    }
    refs["idrid"] = [
        idrid.fingerprints(im)
        for split in idrid.FILES
        for im, _ in idrid.read_source(split, False)
    ]
    for site in ood_data.targets.TARGETS:
        digest = hashlib.sha256()
        refs[site] = []
        for raw, grade in ood_data.targets.records(site, False):
            digest.update(hashlib.sha256(raw).digest() + bytes([grade]))
            refs[site].append(idrid.fingerprints(rgb(raw)))
        prior = oof.study.read(ood_data.targets.OUTPUT / f"{site}_audit.json")
        if digest.hexdigest() != prior["ordered_sha256"]:
            raise ValueError("Changed historical cohort")
    poor = [
        rgb((ood_data.ddr.LOCAL / "test" / name).read_bytes())
        for name in ood_data.poor_files()
    ]
    previous = oof.study.read(ood_data.OUTPUT / "teacher.json")
    if (
        hashlib.sha256(b"".join(im.tobytes() for im in poor)).hexdigest()
        != previous["audit"]["images"]["ungradable"]
    ):
        raise ValueError("Changed DDR probe")
    refs["ddr_ungradable"] = [idrid.fingerprints(im) for im in poor]
    return refs


def screen(keys, patients, refs, *, include_internal=True):
    if len(keys) != len(patients) or not keys:
        raise ValueError("Mismatched fingerprints")
    exact, near = set(), set()
    audit = {}
    banks = {**refs, "within": keys} if include_internal else refs
    for name, bank in banks.items():
        same = candidates = 0
        for i, (h, p) in enumerate(keys):
            for j, (g, q) in enumerate(bank):
                if name == "within" and j >= i:
                    break
                if h == g:
                    same += 1
                    flagged = exact
                elif (p ^ q).bit_count() <= 4:
                    candidates += 1
                    flagged = near
                else:
                    continue
                flagged.add(patients[i])
                if name == "within":
                    flagged.add(patients[j])
        audit[name] = {
            "images": len(bank),
            "exact_pairs": same,
            "perceptual_pairs": candidates,
        }
    return (
        ~np.isin(patients, list(exact)),
        ~np.isin(patients, list(exact | near)),
        audit,
    )


def describe(y, pid, mask):
    return {
        "images": int(mask.sum()),
        "patients": len(np.unique(pid[mask])),
        "grades": np.bincount(y[mask], minlength=5).tolist(),
        "severe_patients": len(np.unique(pid[mask & (y >= 3)])),
    }


def cohort():
    keys, images, patients, grades = [], [], [], []
    for name, pid, grade, _, blob in source.manifest():
        raw = (source.LOCAL / (name + ".jpg")).read_bytes()
        source.check_image(raw, blob)
        im = rgb(raw)
        images.append(np.asarray(im))
        keys.append(idrid.fingerprints(im))
        patients.append(pid)
        grades.append(grade)
    y, pid, images = np.array(grades), np.array(patients), np.stack(images)
    print("Checking previous cohorts", flush=True)
    main, strict, matches = screen(keys, pid, references())
    audit = {
        "key": KEY,
        "matches": matches,
        "images_sha256": hashlib.sha256(images.tobytes()).hexdigest(),
        "all": describe(y, pid, np.ones(len(y), bool)),
        "primary": describe(y, pid, main),
        "sensitivity": describe(y, pid, strict),
    }
    if not main.any():
        raise ValueError("No eligible patients")
    return (
        audit,
        images[main],
        {
            "grades": torch.tensor(y[main]),
            "patients": torch.tensor(pid[main]),
            "strict": torch.tensor(strict[main]),
        },
    )


def prepare():
    torch.set_num_threads(4)
    CACHE.mkdir(exist_ok=True, parents=True)
    audit, images, data = cohort()
    print(audit["matches"], audit["primary"], audit["sensitivity"], flush=True)
    for name in ood_data.ENCODERS:
        print("Extracting", name, flush=True)
        data[name] = ood_data.encode(ood_data.ff.Encoder(name), images, name)
    audit["sha256"] = {k: oof.digest(v) for k, v in data.items()}
    path = OUTPUT / "audit.json"
    if path.exists() and oof.study.read(path) != audit:
        raise ValueError("Changed DeepDRiD audit")
    torch.save(data, CACHE / "features.pt")
    save_result("audit.json", audit, directory=OUTPUT)
    load()


def load():
    audit = oof.study.read(OUTPUT / "audit.json")
    data = torch.load(CACHE / "features.pt", map_location="cpu", weights_only=True)
    if (
        audit["key"] != KEY
        or {k: oof.digest(v) for k, v in data.items()} != audit["sha256"]
    ):
        raise ValueError("Changed external features")
    n = audit["primary"]["images"]
    for k in ood_data.ENCODERS:
        if (
            data[k].shape != (n, KEY["encoders"][k]["width"])
            or not torch.isfinite(data[k]).all()
        ):
            raise ValueError("Invalid features")
    return audit, data


if __name__ == "__main__":
    prepare()
