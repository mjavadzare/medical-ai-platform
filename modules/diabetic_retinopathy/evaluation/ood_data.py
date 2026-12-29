"""Local, aggregate-audited inputs for the OOD and student benchmarks."""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image, ImageFilter

from modules.diabetic_retinopathy.datasets.dataset import RetinopathyDataset
from modules.diabetic_retinopathy.evaluation import ddr_sample as ddr
from modules.diabetic_retinopathy.evaluation import multisource_targets as targets
from modules.diabetic_retinopathy.evaluation.fit_selective import split
from modules.diabetic_retinopathy.training import foundation_features as ff
from modules.diabetic_retinopathy.training.frame_features import (
    PREPROCESSING,
    ROOT,
    WORK,
    partitions,
)

CACHE = WORK / "ood"
OUTPUT = ROOT / "reports/ood"
URL = "https://zenodo.org/records/10519652/files/pneumoniamnist.npz?download=1"
SHA = "e1792d3f03751cb101e99f19a63b3c1941436c988665f47853417b05be250cd8"
ENCODERS = ("dinov3", "convnextv2")


def indices(val):
    return split(val.diagnosis.to_numpy(), val.group_id.to_numpy())


def poor_files():
    ddr.manifest()
    files = [
        r.split()[0]
        for r in (ddr.LOCAL / "test.txt").read_text().splitlines()
        if r.split()[-1] == "5"
    ]
    return sorted(files, key=lambda s: hashlib.sha256(s.encode()).digest())[:60]


def resize(image):
    return np.asarray(image.convert("RGB").resize((224, 224), Image.Resampling.LANCZOS))


def probes(frames, download):
    path = ROOT / "data/external/pneumoniamnist.npz"
    if download and not path.exists():
        torch.hub.download_url_to_file(URL, str(path), hash_prefix=SHA)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected X-ray archive")
    with np.load(path, allow_pickle=False) as data:
        x = data["test_images"]
        ix = np.random.default_rng(10).permutation(len(x))[:128]
        yield "xray", np.stack([resize(Image.fromarray(x[i])) for i in ix])
    val = frames["val"]
    test, _ = indices(val)
    dataset = RetinopathyDataset(val.iloc[test])
    yield (
        "blur",
        np.stack(
            [
                np.asarray(image.filter(ImageFilter.GaussianBlur(5)))
                for image, _ in dataset
            ]
        ),
    )
    files = poor_files()
    if download:
        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(ddr.download, ["test/" + name for name in files]))
    images = []
    for name in files:
        with Image.open(ddr.LOCAL / "test" / name) as im:
            images.append(resize(im))
    yield "ungradable", np.stack(images)
    for site in targets.TARGETS:
        images, y, mask, audit = targets.cohort(site, False)
        previous, _, old, _, screen = targets.load(site)
        if (
            previous != audit
            or not np.array_equal(old, y)
            or not np.array_equal(mask, screen)
        ):
            raise ValueError("Changed target cohort")
        yield site, images[mask]


@torch.no_grad()
def encode(model, images, name):
    mean, std = [torch.tensor(PREPROCESSING[k]) for k in ("mean", "std")]
    chunks = []
    for batch in torch.from_numpy(images).split(16):
        out = model(((batch.float() / 255 - mean) / std).permute(0, 3, 1, 2))
        chunks.append(out[:, : ff.MODELS[name]["width"]].contiguous())
    return torch.cat(chunks)


def prepare(download):
    torch.set_num_threads(4)
    CACHE.mkdir(parents=True, exist_ok=True)
    frames, digest = partitions()
    models = {k: ff.Encoder(k) for k in ENCODERS}
    for key, images in probes(frames, download):
        audit = {
            "split": digest,
            "images": hashlib.sha256(images.tobytes()).hexdigest(),
            "n": len(images),
            "version": 1,
            "preprocessing": PREPROCESSING,
        }
        for name, model in models.items():
            if name == "dinov3" and key in targets.TARGETS:
                continue
            path = CACHE / f"{key}_{name}.pt"
            identity = dict(audit, encoder=ff.MODELS[name])
            if path.exists() and torch.load(path, weights_only=True)["key"] == identity:
                continue
            print(key, name, len(images), flush=True)
            x = encode(model, images, name)
            torch.save({"key": identity, "x": x}, path)


def load(key, name, digest, n):
    record = torch.load(
        CACHE / f"{key}_{name}.pt", weights_only=True, map_location="cpu"
    )
    x, meta = record["x"], record["key"]
    if (
        meta["split"] != digest
        or meta["encoder"] != ff.MODELS[name]
        or meta["version"] != 1
        or meta["preprocessing"] != PREPROCESSING
        or meta["n"] != n
        or x.shape != (n, ff.MODELS[name]["width"])
        or not torch.isfinite(x).all()
    ):
        raise ValueError("Incorrect OOD cache")
    return x, meta["images"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    prepare(parser.parse_args().download)
