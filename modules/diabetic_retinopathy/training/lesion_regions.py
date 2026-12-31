"""Rebuild screened bilateral bags from original photos, before 224-pixel resizing."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from itertools import islice

import cv2
import numpy as np
import torch
from PIL import Image

from modules.diabetic_retinopathy.evaluation import deepdrid, idrid, odir, tianjin
from modules.diabetic_retinopathy.evaluation import patient_data as external
from modules.diabetic_retinopathy.training import multiview_data as data
from modules.diabetic_retinopathy.training import multiview_download as src
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training.train_grl import save_result

OUTPUT = data.OUTPUT.parent / "lesion_specialist"
CACHE = data.CACHE.parent / "lesion_specialist"
SIZES = (224, 512)
GRID = 8
CHANNELS = 25
CONFIG = {
    "sizes": list(SIZES),
    "grid": GRID,
    "channels": CHANNELS,
    "windows": [7, 17, 33],
    "version": 1,
}


def regions(rgb):
    """Local candidate features. Last column is the usable fraction of the tile."""
    n = len(rgb)
    if n not in SIZES or rgb.shape != (n, n, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected a square RGB image")
    r, g, b = cv2.split(rgb.astype(np.float32))
    field = cv2.erode((r > 24).astype(np.uint8), np.ones((17, 17), np.uint8)).astype(
        np.float32
    )

    def pool(a):
        return cv2.resize(a, (GRID, GRID), interpolation=cv2.INTER_AREA).ravel()

    frac = pool(field)

    def mean(a):
        return pool(a * field) / np.maximum(frac, 0.05)

    out = [mean(c) for c in (r, g, b, r - g, g - b)]
    out.append(np.sqrt(np.maximum(mean(g * g) - mean(g) ** 2, 0)))
    smooth = cv2.blur(g, (3, 3))
    for width in CONFIG["windows"]:
        background = cv2.blur(g, (width, width))
        diff = (smooth - background) / (background + 16)
        # Bright and dark small structures at fixed pixel scales.
        for a in (diff, -diff):
            positive = cv2.max(a, 0)
            out.extend(
                [
                    mean(positive),
                    np.sqrt(mean(positive * positive)),
                    mean((a > 0.10).astype(np.float32)),
                ]
            )
    # Color channels and texture above plus 18 response features.
    return np.stack([*out, frac], 1)


def extract(raw):
    with Image.open(BytesIO(raw)) as image:
        im = image.convert("RGB")
        small = im.resize((224, 224), Image.Resampling.LANCZOS)
        large = im.resize((512, 512), Image.Resampling.LANCZOS)
        return (
            idrid.fingerprints(small),
            np.stack([regions(np.asarray(v)) for v in (small, large)]),
            min(im.size),
        )


def read_rows(site):
    if site == "train":
        rows, files = src.manifest()
        for names, y in rows.values():
            photos = []
            for name in names:
                raw = (src.LOCAL / (name + ".jpg")).read_bytes()
                src.src.check_image(raw, files[name][1])
                photos.append(raw)
            yield y, photos
    elif site == "eyepacs":
        yield from external.src.eyepacs()
    elif site == "tianjin":
        for grades, pair in tianjin.src.records():
            photos = []
            for path, _, sha in pair:
                raw = path.read_bytes()
                if hashlib.sha256(raw).hexdigest() != sha:
                    raise ValueError("Changed Tianjin photo")
                photos.append(raw)
            yield grades, photos
    elif site == "odir":
        rows, inventory = odir.records()
        if inventory != oof.study.read(odir.OUTPUT / "audit.json")["inventory"]:
            raise ValueError("Changed ODIR subset")
        yield from rows
    else:
        raise ValueError("Unknown cohort")


def validate(entry, site):
    x, y, strict = entry["x"], entry["grades"], entry["strict"]
    if (
        x.shape != (len(y), 2, 2 if site == "train" else 1, 2, 64, CHANNELS)
        or not torch.isfinite(x).all()
        or y.shape != (len(x), 2)
        or strict.shape != (len(x),)
        or strict.dtype != torch.bool
    ):
        raise ValueError("Invalid region bank")
    return {name: oof.digest(value) for name, value in entry.items()}


def load(site):
    audit = oof.study.read(OUTPUT / "regions.json")
    entry = torch.load(CACHE / (site + ".pt"), weights_only=True, map_location="cpu")
    if audit["config"] != CONFIG or audit["sites"][site]["hashes"] != validate(
        entry, site
    ):
        raise ValueError("Changed image regions")
    return entry


def screen(site, keys, refs, y, digest):
    if site == "train":
        keep, info = data.screen(keys, refs["deepdrid_validation"])
        audit, _, expected = data.load("convnextv2")
        if info != audit["key"]["screen"] or keys != refs["deepdrid_train"]:
            raise ValueError("Changed training sample")
        mask = torch.ones(int(keep.sum()), dtype=torch.bool)
    else:
        keep, strict, info = external.screen(keys, 2, refs)
        if site == "eyepacs":
            entry = external.load(site)
            old = oof.study.read(external.OUTPUT / "audit.json")["cohorts"][site]
            if digest != old["source_sha256"]:
                raise ValueError("EyePACS order changed")
        elif site == "tianjin":
            entry = tianjin.load()
            old = oof.study.read(tianjin.study.OUTPUT / "audit.json")
            if digest != old["sha256"]:
                raise ValueError("Tianjin order changed")
        else:
            entry = odir.load()
            old = oof.study.read(odir.OUTPUT / "audit.json")
        expected = entry["grades"]
        mask = torch.tensor(strict[keep])
        if old["overlap"] != info or not torch.equal(mask, entry["strict"]):
            raise ValueError("Changed bilateral screen")
        refs[site] = keys
    if not torch.equal(y[keep], expected):
        raise ValueError("Patient labels changed")
    return keep, mask


def extract_batch(site, offset, photos, pool):
    """Checkpoint expensive pixel processing, but always replay source screening."""
    path = CACHE / f"tiles_{site}_{offset}.pt"
    key = (CONFIG, [hashlib.sha256(p).hexdigest() for p in photos])
    if path.exists():
        record = torch.load(path, weights_only=True, map_location="cpu")
        if record["key"] == key:
            x = record["tiles"]
            if record["digest"] != oof.digest(x):
                raise ValueError("Damaged tile checkpoint")
            return zip(record["keys"], x.numpy(), record["sizes"], strict=True)
    keys, features, sizes = zip(*pool.map(extract, photos), strict=True)
    x = torch.from_numpy(np.stack(features))
    tmp = path.with_suffix(".tmp")
    torch.save(
        {"key": key, "tiles": x, "keys": keys, "sizes": sizes, "digest": oof.digest(x)},
        tmp,
    )
    tmp.replace(path)
    return zip(keys, features, sizes, strict=True)


def prepare_site(site, refs, pool):
    keys, labels, features, sizes = [], [], [], []
    digest = hashlib.sha256()
    rows = read_rows(site)
    while batch := list(islice(rows, 40)):
        photos = []
        for grades, files in batch:
            labels.append(grades)
            digest.update(bytes(grades))
            for raw in files:
                digest.update(hashlib.sha256(raw).digest())
                photos.append(raw)
        for key, x, size in extract_batch(site, len(keys), photos, pool):
            keys.append(key)
            features.append(x)
            sizes.append(size)
        if len(labels) % 400 == 0:
            print(site, len(labels), flush=True)
    y = torch.tensor(labels)
    sha = digest.hexdigest()
    keep, mask = screen(site, keys, refs, y, sha)
    x = torch.from_numpy(
        np.stack(features).reshape(len(y), 2, -1, 2, 64, CHANNELS)[keep]
    )
    edge = np.reshape(sizes, (len(y), -1))[keep]
    entry = {"x": x, "grades": y[keep], "strict": mask}
    report = {
        "hashes": validate(entry, site),
        "source": sha,
        "patients": len(x),
        "strict": int(mask.sum()),
        "photos": int(edge.size),
        "short_edge_min": int(edge.min()),
        "below_512": int((edge < 512).sum()),
        "empty_fields": int((x[:, :, :, 1, :, -1].amax(-1) < 0.25).sum()),
    }
    torch.save(entry, CACHE / (site + ".pt"))
    print(site, report["patients"], "verified", flush=True)
    return report


def prepare():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    CACHE.mkdir(parents=True, exist_ok=True)
    refs = external.references()
    sites = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for site in ("train", "eyepacs", "tianjin", "odir"):
            if site == "tianjin":
                refs["mfiddr"] = [
                    idrid.fingerprints(deepdrid.rgb(raw))
                    for _, files in external.src.mfiddr()
                    for raw in files
                ]
            sites[site] = prepare_site(site, refs, pool)
            save_result(
                "regions.json", {"config": CONFIG, "sites": sites}, directory=OUTPUT
            )
            load(site)


if __name__ == "__main__":
    prepare()
