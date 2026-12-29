"""Form complete patient tensors and screen training images against validation."""

import hashlib
from collections import Counter

import numpy as np
import torch
from PIL import Image

from modules.diabetic_retinopathy.evaluation import deepdrid, idrid, ood_data
from modules.diabetic_retinopathy.training import multiview_download as source
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training.train_grl import save_result

OUTPUT = deepdrid.OUTPUT.parent / "multiview"
CACHE = deepdrid.CACHE.parent / "multiview"
ENCODERS = ("convnextv2", "dinov3")


def screen(train, validation):
    if not train or len(train) % 4 or not validation:
        raise ValueError("Expected complete training patients and validation bank")
    counts = Counter(h for h, _ in train)
    bank = {h for h, _ in validation}
    exact = np.array([counts[h] > 1 or h in bank for h, _ in train])
    near = np.array(
        [any((p ^ q).bit_count() <= 4 for _, q in validation) for _, p in train]
    )
    return ~(exact | near).reshape(-1, 4).any(1), {
        "exact_rows_internal": sum(n for n in counts.values() if n > 1),
        "exact_rows_cross": sum(h in bank for h, _ in train),
        "candidate_rows_cross": int(near.sum()),
        "candidate_pairs_internal": idrid.candidate_pairs([p for _, p in train]),
    }


def read(path, blob):
    raw = path.read_bytes()
    source.src.check_image(raw, blob)
    return deepdrid.rgb(raw)


def counts(y):
    return {
        "patients": len(y),
        "patient_grades": torch.bincount(y.amax(1), minlength=5).tolist(),
        "eye_grades": torch.bincount(y.flatten(), minlength=5).tolist(),
        "discordant": int((y[:, 0] != y[:, 1]).sum()),
    }


def validation():
    audit, data = deepdrid.load()
    records = source.src.manifest()
    groups, excluded = source.groups((source.src.LOCAL / source.src.CSV).read_bytes())
    if excluded or len(records) != len(data["patients"]):
        raise ValueError("Incomplete evaluation")
    for i, (name, pid, grade, _, _) in enumerate(records):
        if (
            name != groups[pid][0][i % 4]
            or pid != data["patients"][i]
            or grade != data["grades"][i]
        ):
            raise ValueError("Wrong patient, eye or field order")
    y = data["grades"].reshape(-1, 2, 2)[:, :, 0]
    return audit, data, y


def prepare():
    torch.set_num_threads(4)
    CACHE.mkdir(exist_ok=True, parents=True)
    rows, files = source.manifest()
    audit, _, val_y = validation()
    bank = [
        idrid.fingerprints(read(source.src.LOCAL / (name + ".jpg"), blob))
        for name, _, _, _, blob in source.src.manifest()
    ]
    print("Screening", len(files), "training views", flush=True)
    images = np.stack(
        [
            np.asarray(read(source.LOCAL / (name + ".jpg"), blob))
            for name, (_, blob) in files.items()
        ]
    )
    keys = [idrid.fingerprints(Image.fromarray(a)) for a in images]
    keep, info = screen(keys, bank)
    y = torch.tensor([grades for _, grades in rows.values()])[keep]
    images = images[np.repeat(keep, 4)]
    report = {
        "reference": audit["key"],
        "validation_sha256": audit["sha256"],
        "csv": source.CSV_SHA,
        "inventory": source.LIST_SHA,
        "nonstandard": 4,
        "screen": info,
        "screened_out": int((~keep).sum()),
        "train": counts(y),
        "validation": counts(val_y),
        "images": hashlib.sha256(images.tobytes()).hexdigest(),
        "labels": oof.digest(y),
    }
    print(info, report["train"], report["validation"], flush=True)
    hashes = {}
    for name in ENCODERS:
        path = CACHE / (name + ".pt")
        if path.exists():
            entry = torch.load(path, weights_only=True, map_location="cpu")
            if entry["key"] != report:
                raise ValueError("Changed feature metadata")
            x = entry["x"]
        else:
            print("Extracting", name, flush=True)
            model = ood_data.ff.Encoder(name)
            chunks = []
            for i in range(0, len(images), 128):
                chunks.append(ood_data.encode(model, images[i : i + 128], name))
                print(name, min(i + 128, len(images)), flush=True)
            x = torch.cat(chunks).reshape(len(y), 2, 2, -1)
            torch.save({"key": report, "x": x, "y": y}, path)
        hashes[name] = oof.digest(x)
    result = {"key": report, "features": hashes}
    dest = OUTPUT / "audit.json"
    if dest.exists() and oof.study.read(dest) != result:
        raise ValueError("Changed feature audit")
    save_result(dest.name, result, directory=OUTPUT)
    for name in ENCODERS:
        load(name)


def load(name):
    audit = oof.study.read(OUTPUT / "audit.json")
    data = torch.load(CACHE / (name + ".pt"), weights_only=True, map_location="cpu")
    x, y = data["x"], data["y"]
    key = audit["key"]
    if (
        data["key"] != key
        or key["reference"] != deepdrid.KEY
        or key["csv"] != source.CSV_SHA
        or key["inventory"] != source.LIST_SHA
        or oof.digest(x) != audit["features"][name]
        or oof.digest(y) != key["labels"]
        or x.shape != (len(y), 2, 2, ood_data.ff.MODELS[name]["width"])
        or counts(y) != key["train"]
        or not torch.isfinite(x).all()
    ):
        raise ValueError("Invalid training features")
    return audit, x, y


if __name__ == "__main__":
    prepare()
