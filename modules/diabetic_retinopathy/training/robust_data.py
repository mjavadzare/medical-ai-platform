"""Build patient-aligned transformed features from screened DeepDRiD training files."""

import hashlib
from io import BytesIO

import cv2 as cv
import numpy as np
import torch
from PIL import Image

from modules.diabetic_retinopathy.evaluation import idrid, ood_data
from modules.diabetic_retinopathy.training import multiview_data as data
from modules.diabetic_retinopathy.training import multiview_download as source
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training.train_grl import save_result

OUTPUT = data.OUTPUT.parent / "robust_grading"
CACHE = data.CACHE.parent / "robust_grading"
FAMILIES = ("resolution", "geometry", "interpolation")
SETTINGS = {
    "version": 1,
    "seed": 42,
    "sizes": [128, 160, 192],
    "filters": ["BILINEAR", "BICUBIC", "BOX"],
    "sides": [160, 216],
    "max_difference": 24,
}


def parameters(index):
    rng = np.random.default_rng([SETTINGS["seed"], index])
    low, high = SETTINGS["sides"]
    w = int(rng.integers(low, high + 1))
    gap = SETTINGS["max_difference"]
    h = int(rng.integers(max(low, w - gap), min(high, w + gap) + 1))
    return (
        w,
        h,
        int(rng.integers(225 - w)),
        int(rng.integers(225 - h)),
        int(rng.choice(SETTINGS["sizes"])),
        str(rng.choice(SETTINGS["filters"])),
    )


def variants(native, index):
    w, h, left, top, size, method = parameters(index)
    clean = np.asarray(native.resize((224, 224), Image.Resampling.LANCZOS))
    small = cv.resize(clean, (size, size), interpolation=cv.INTER_AREA)
    canvas = np.zeros_like(clean)
    canvas[top : top + h, left : left + w] = native.resize(
        (w, h), Image.Resampling.LANCZOS
    )
    return clean, {
        "resolution": cv.resize(small, (224, 224), interpolation=cv.INTER_LINEAR),
        "geometry": canvas,
        "interpolation": np.asarray(
            native.resize((224, 224), Image.Resampling[method])
        ),
    }


def rebuild():
    audit, _, y = data.load(data.ENCODERS[0])
    rows, files = source.manifest()
    bank = [
        idrid.fingerprints(data.read(source.src.LOCAL / (name + ".jpg"), blob))
        for name, _, _, _, blob in source.src.manifest()
    ]
    keys = [
        idrid.fingerprints(data.read(source.LOCAL / (name + ".jpg"), blob))
        for name, (_, blob) in files.items()
    ]
    keep, info = data.screen(keys, bank)
    grades = torch.tensor([labels for _, labels in rows.values()])[keep]
    if not torch.equal(grades, y) or info != audit["key"]["screen"]:
        raise ValueError("Changed patient screen")
    digest = hashlib.sha256()
    images = {k: [] for k in FAMILIES}
    selected = [views for (views, _), ok in zip(rows.values(), keep, strict=True) if ok]
    for i, views in enumerate(selected):
        for name in views:
            raw = (source.LOCAL / (name + ".jpg")).read_bytes()
            source.src.check_image(raw, files[name][1])
            with Image.open(BytesIO(raw)) as im:
                base, aug = variants(im.convert("RGB"), i)
            digest.update(base.tobytes())
            for k in FAMILIES:
                images[k].append(aug[k])
        if (i + 1) % 50 == 0:
            print("Training patients", i + 1, flush=True)
    if digest.hexdigest() != audit["key"]["images"]:
        raise ValueError("Changed clean training images or view order")
    return audit, {k: np.stack(x) for k, x in images.items()}


def load(name):
    audit, clean, y = data.load(name)
    report = oof.study.read(OUTPUT / "features.json")
    if report["audit"] != audit or report["settings"] != SETTINGS:
        raise ValueError("Stale feature settings")
    banks = []
    for kind in FAMILIES:
        entry = torch.load(
            CACHE / f"{name}_{kind}.pt", weights_only=True, map_location="cpu"
        )
        x = entry["x"]
        if (
            entry["key"] != [name, kind, SETTINGS, report["images"][kind], audit]
            or x.shape != clean.shape
            or not torch.isfinite(x).all()
            or oof.digest(x) != report["features"][name][kind]
        ):
            raise ValueError("Changed transformed features")
        banks.append(x)
    return report, clean, torch.stack(banks), y


def prepare():
    torch.set_num_threads(4)
    CACHE.mkdir(exist_ok=True, parents=True)
    print("Checking original training screen", flush=True)
    audit, images = rebuild()
    digests = {kind: hashlib.sha256(x).hexdigest() for kind, x in images.items()}
    features = {}
    for name in data.ENCODERS:
        model = ood_data.ff.Encoder(name)
        features[name] = {}
        for kind, batch in images.items():
            path = CACHE / f"{name}_{kind}.pt"
            key = [name, kind, SETTINGS, digests[kind], audit]
            if path.exists():
                entry = torch.load(path, weights_only=True, map_location="cpu")
                if entry["key"] != key or entry["sha"] != oof.digest(entry["x"]):
                    raise ValueError("Mismatched feature cache")
                x = entry["x"]
            else:
                chunks = []
                for i in range(0, len(batch), 128):
                    chunks.append(ood_data.encode(model, batch[i : i + 128], name))
                    print(name, kind, min(i + 128, len(batch)), flush=True)
                x = torch.cat(chunks).reshape(-1, 2, 2, model.model.num_features)
                torch.save({"key": key, "x": x, "sha": oof.digest(x)}, path)
            features[name][kind] = oof.digest(x)
    result = {
        "audit": audit,
        "settings": SETTINGS,
        "images": digests,
        "features": features,
    }
    dest = OUTPUT / "features.json"
    if dest.exists() and result != oof.study.read(dest):
        raise ValueError("Unexpected training features")
    save_result(dest.name, result, directory=OUTPUT)
    for name in data.ENCODERS:
        load(name)


if __name__ == "__main__":
    prepare()
