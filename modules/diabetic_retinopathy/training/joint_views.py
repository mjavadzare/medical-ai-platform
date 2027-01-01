"""Encode matched changes at the two input resolutions in the historical patient order."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import cv2
import numpy as np
import torch
from PIL import Image

from modules.diabetic_retinopathy.evaluation import ood_data
from modules.diabetic_retinopathy.training import counterfactual_data as cf
from modules.diabetic_retinopathy.training import lesion_regions as regions
from modules.diabetic_retinopathy.training import multiview_data as mv
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training.train_grl import save_result

CACHE = cf.CACHE.parent / "joint_fusion"
OUTPUT = cf.OUTPUT.parent / "joint_fusion"
CONFIG = {
    "encoder": ood_data.ff.MODELS["dinov3"],
    "processing": ood_data.PREPROCESSING,
    "changes": cf.CONFIG,
    "seed": 42,
    "version": 1,
}


def assignment(n):
    return np.random.default_rng(CONFIG["seed"]).permutation(n) % len(cf.VIEWS)


def screen():
    refs = regions.CACHE / "references.json"
    if refs.exists():
        reference = json.loads(refs.read_text(encoding="utf8"))
        keys, bank = reference["deepdrid_train"], reference["deepdrid_validation"]
    else:
        keys = [
            regions.idrid.fingerprints(regions.deepdrid.rgb(raw))
            for _, files in regions.read_rows("train")
            for raw in files
        ]
        bank = [
            regions.idrid.fingerprints(
                mv.read(mv.source.src.LOCAL / (name + ".jpg"), blob)
            )
            for name, _, _, _, blob in mv.source.src.manifest()
        ]
    keep, info = mv.screen(keys, bank)
    meta, _, grades = mv.load("dinov3")
    if info != meta["key"]["screen"] or keep.sum() != len(grades):
        raise ValueError("Changed source screen")
    return keep, meta["key"]["images"], grades


def views(pair):
    raw, name = pair
    with Image.open(BytesIO(raw)) as image:
        rgb = image.convert("RGB")
        small, large = [
            np.asarray(rgb.resize((size, size), Image.Resampling.LANCZOS))
            for size in (224, 512)
        ]
    return (
        small,
        cf.transform(small, name),
        regions.regions(large),
        regions.regions(cf.transform(large, name)),
    )


def source(pool):
    keep, expected, grades = screen()
    bank = regions.load("train")
    ids = assignment(len(grades))
    digest = hashlib.sha256()
    changed = []
    local = []
    iterator = regions.read_rows("train")
    for ok in keep:
        y, files = next(iterator)
        if not ok:
            continue
        i = len(local)
        np.testing.assert_array_equal(y, grades[i].numpy())
        name = cf.VIEWS[ids[i]]
        clean, aug, x, v = zip(
            *pool.map(views, [(raw, name) for raw in files]), strict=True
        )
        for im in clean:
            digest.update(im.tobytes())
        np.testing.assert_array_equal(
            np.stack(x), bank["x"][i, :, :, 1].flatten(0, 1).numpy()
        )
        local.append(np.stack(v))
        changed.extend(aug)
        if len(local) % 50 == 0:
            print("Verified training patients", len(local), flush=True)
    if digest.hexdigest() != expected or next(iterator, None) is not None:
        raise ValueError("Changed clean source pixels")
    return np.stack(changed), {
        "local": torch.from_numpy(np.stack(local)).reshape(len(grades), 2, 2, 64, 25),
        "family": torch.from_numpy(ids),
    }


def target(site, pool):
    ix, wanted, files = cf.sample_photos(site)
    old = cf.load(site)
    np.testing.assert_array_equal(ix, old["index"].numpy())
    _, aug, x, v = zip(
        *pool.map(views, [(raw, "compound") for raw in files]), strict=True
    )
    np.testing.assert_array_equal(np.stack(x), wanted.flatten(0, 1).numpy())
    np.testing.assert_array_equal(np.stack(v), old["changed"].flatten(0, 1).numpy())
    return np.stack(aug), {"index": old["index"], "local": old["changed"]}


@torch.no_grad()
def encode(net, site, images):
    chunks = []
    for i in range(0, len(images), 64):
        batch = images[i : i + 64]
        path = CACHE / f"{site}_{i}.pt"
        key = (CONFIG, hashlib.sha256(batch.tobytes()).hexdigest())
        if path.exists():
            entry = torch.load(path, map_location="cpu", weights_only=True)
            if entry["key"] != key or oof.digest(entry["x"]) != entry["hash"]:
                raise ValueError("Changed global chunk")
            x = entry["x"]
        else:
            x = ood_data.encode(net, batch, "dinov3")
            tmp = path.with_suffix(".tmp")
            torch.save({"x": x, "key": key, "hash": oof.digest(x)}, tmp)
            tmp.replace(path)
        chunks.append(x)
        print(site, "encoded", i + len(x), flush=True)
    return torch.cat(chunks)


def prepare():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    CACHE.mkdir(parents=True, exist_ok=True)
    net = ood_data.ff.Encoder("dinov3")
    report = (
        oof.study.read(OUTPUT / "views.json")
        if (OUTPUT / "views.json").exists()
        else {"config": CONFIG, "sites": {}}
    )
    if report["config"] != CONFIG:
        raise ValueError("Changed view settings")
    with ThreadPoolExecutor(3) as pool:
        for site in ("train", "eyepacs", "tianjin", "odir"):
            path = CACHE / (site + ".pt")
            if path.exists() and site in report["sites"]:
                entry = load(site)
            else:
                images, entry = source(pool) if site == "train" else target(site, pool)
                entry["global"] = encode(net, site, images).reshape(
                    *entry["local"].shape[:-2], -1
                )
                tmp = path.with_suffix(".tmp")
                torch.save({"config": CONFIG, "entry": entry}, tmp)
                tmp.replace(path)
            hashes = {k: oof.digest(v) for k, v in entry.items()}
            if report["sites"].setdefault(site, hashes) != hashes:
                raise ValueError("Changed image features")
            save_result("views.json", report, directory=OUTPUT)
            load(site)


def load(site):
    report = oof.study.read(OUTPUT / "views.json")
    record = torch.load(CACHE / (site + ".pt"), map_location="cpu", weights_only=True)
    entry = record["entry"]
    if (
        report["config"] != CONFIG
        or record["config"] != CONFIG
        or report["sites"][site] != {k: oof.digest(v) for k, v in entry.items()}
        or entry["global"].shape != (*entry["local"].shape[:-2], 384)
        or not all(t.isfinite().all() for t in entry.values())
    ):
        raise ValueError("Changed paired views")
    return entry


if __name__ == "__main__":
    prepare()
