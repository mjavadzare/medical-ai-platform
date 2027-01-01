"""Paired acquisition changes with an annotation-based whole-image contrast guard."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import cv2
import numpy as np
import torch
from PIL import Image

from modules.diabetic_retinopathy.training import explicit_data as masks
from modules.diabetic_retinopathy.training import lesion_regions as regions
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training.train_grl import save_result

CACHE = masks.CACHE.parent / "counterfactual"
OUTPUT = masks.OUTPUT.parent / "counterfactual"
VIEWS = ("exposure", "color", "blur", "jpeg")
LEVELS = (1.0, 0.5, 0.25, 0.125, 0.0)
CONFIG = {
    "views": list(VIEWS),
    "levels": list(LEVELS),
    "min_ratio": 0.7,
    "mass": 0.9,
    "window": 13,
    "sample": 64,
    "seed": 42,
    "version": 1,
}


def transform(rgb, name):
    def cast(x):
        return np.clip(np.rint(x), 0, 255).astype(np.uint8)

    if name == "exposure":
        return cast(rgb * 0.72 + 5)
    if name == "color":
        return cast(rgb * [1.15, 0.88, 0.76])
    if name == "blur":
        return cv2.GaussianBlur(rgb, (7, 7), 1.15)
    if name == "compound":
        rgb = cv2.GaussianBlur(cast(rgb * [0.81, 0.74, 0.93] + 4), (7, 7), 0.85)
    elif name != "jpeg":
        raise ValueError("Unknown acquisition change")
    ok, encoded = cv2.imencode(
        ".jpg",
        rgb[:, :, ::-1],
        [cv2.IMWRITE_JPEG_QUALITY, 45 if name == "jpeg" else 60],
    )
    if not ok:
        raise ValueError("JPEG failure")
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)[:, :, ::-1].copy()


def contrast(rgb):
    g = rgb[:, :, 1].astype(np.float32)
    return g - cv2.blur(g, (CONFIG["window"],) * 2)


def retention(base, changed, labels):
    """Fraction of contrast mass meeting the signed margin, by present class."""
    ratios = []
    for label in labels:
        a = base[label]
        mass = np.abs(a)
        if len(a):
            keep = np.sign(a) * changed[label] >= CONFIG["min_ratio"] * mass
            ratios.append(
                float(mass[keep].sum() / mass.sum()) if mass.sum() > 0 else 0.0
            )
    if not ratios:
        raise ValueError("Missing annotations")
    return min(ratios)


def guard(rgb, view, labels):
    base = contrast(rgb)
    for alpha in LEVELS:
        candidate = cv2.addWeighted(view, alpha, rgb, 1 - alpha, 0)
        if not alpha or retention(base, contrast(candidate), labels) >= CONFIG["mass"]:
            return candidate, alpha
    raise AssertionError("Missing identity fallback")


def original(raw):
    with Image.open(BytesIO(raw)) as im:
        return np.asarray(
            im.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        )


def variants(row):
    rgb = original(row["image"]["bytes"])
    targets = []
    labels = []
    for k in masks.LABELS:
        with Image.open(BytesIO(row["mask_" + k]["bytes"])) as im:
            a = np.asarray(im)
            targets.append(masks.occupancy(a))
            labels.append(
                cv2.resize(
                    a.astype(np.float32), (512, 512), interpolation=cv2.INTER_AREA
                )
                > 0
            )
    clean = regions.regions(rgb)
    views = []
    guarded = []
    levels = []
    for name in VIEWS:
        shifted = transform(rgb, name)
        safe, alpha = guard(rgb, shifted, labels)
        levels.append(alpha)
        views.append(regions.regions(shifted))
        guarded.append(views[-1] if alpha == 1 else regions.regions(safe))
    views.append(regions.regions(transform(rgb, "compound")))
    return clean, np.stack(targets, 1), np.stack(views), np.stack(guarded), levels


def idrid(split, pool):
    import pyarrow.parquet as pq

    bank = masks.load(split)
    rows = {}
    for path, sha in masks.masks.files(split):
        masks.masks.verify(path, sha)
        for batch in pq.ParquetFile(path).iter_batches(3):
            for x, y, views, guarded, levels in pool.map(variants, batch.to_pylist()):
                key = x.tobytes()
                if key in rows:
                    raise ValueError("Ambiguous photo")
                rows[key] = (y, views, guarded, levels)
    selected = [rows[x.numpy().tobytes()] for x in bank["x"]]
    y, views, safe, levels = (
        torch.from_numpy(np.stack(items)) for items in zip(*selected, strict=True)
    )
    if not torch.equal(y, bank["y"]):
        raise ValueError("Mask order mismatch")
    return {**bank, "views": views, "guarded": safe, "levels": levels}


def sample_photos(site):
    bank = regions.load(site)
    ix = np.sort(
        np.random.default_rng(CONFIG["seed"]).choice(
            len(bank["x"]), CONFIG["sample"], replace=False
        )
    )
    wanted = bank["x"][ix, :, 0, 1]
    lookup = {}
    for path in regions.CACHE.glob(f"tiles_{site}_*.pt"):
        entry = torch.load(path, weights_only=True, map_location="cpu")
        if entry["key"][0] != regions.CONFIG or entry["digest"] != oof.digest(
            entry["tiles"]
        ):
            raise ValueError("Changed tile bank")
        digests = entry["key"][1]
        for i, pair in enumerate(entry["tiles"][:, 1].reshape(-1, 2, 64, 25)):
            lookup[oof.digest(pair)] = tuple(digests[2 * i : 2 * i + 2])
    ids = [lookup[oof.digest(x)] for x in wanted]
    selected = set(ids)
    photos = {}
    for grades, files in regions.read_rows(site):
        key = tuple(hashlib.sha256(raw).hexdigest() for raw in files)
        if key in selected:
            photos[key] = (grades, files)
    np.testing.assert_array_equal(
        [photos[k][0] for k in ids], bank["grades"][ix].numpy()
    )
    return ix, wanted, [raw for k in ids for raw in photos[k][1]]


def external(site, pool):
    ix, wanted, files = sample_photos(site)

    def process(raw):
        rgb = original(raw)
        return regions.regions(rgb), regions.regions(transform(rgb, "compound"))

    clean, views = zip(*pool.map(process, files), strict=True)
    np.testing.assert_array_equal(np.stack(clean), wanted.flatten(0, 1).numpy())
    return {
        "index": torch.from_numpy(ix),
        "changed": torch.from_numpy(np.stack(views)).reshape_as(wanted),
    }


def prepare():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    CACHE.mkdir(exist_ok=True, parents=True)
    audit = {"config": CONFIG, "banks": {}}
    with ThreadPoolExecutor(3) as pool:
        for key in ("train", "test", "eyepacs", "tianjin", "odir"):
            entry = (
                idrid(key, pool) if key in ("train", "test") else external(key, pool)
            )
            torch.save(entry, CACHE / (key + ".pt"))
            report = {"hashes": {k: oof.digest(v) for k, v in entry.items()}}
            if "levels" in entry:
                report["strength_counts"] = {
                    name: [int((levels == a).sum()) for a in LEVELS]
                    for name, levels in zip(VIEWS, entry["levels"].T, strict=True)
                }
            audit["banks"][key] = report
            save_result("views.json", audit, directory=OUTPUT)
            print(key, "verified", flush=True)


def load(key):
    audit = oof.study.read(OUTPUT / "views.json")
    entry = torch.load(CACHE / (key + ".pt"), weights_only=True, map_location="cpu")
    if audit["config"] != CONFIG or audit["banks"][key]["hashes"] != {
        k: oof.digest(v) for k, v in entry.items()
    }:
        raise ValueError("Changed counterfactual views")
    return entry


if __name__ == "__main__":
    prepare()
