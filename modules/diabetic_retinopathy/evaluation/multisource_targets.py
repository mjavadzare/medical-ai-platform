"""Audit two independent target cohorts and cache frozen features locally."""

import argparse
import hashlib
import json
from io import BytesIO

import numpy as np
import pandas as pd
import torch
from PIL import Image

from modules.diabetic_retinopathy.evaluation import ddr_sample, idrid
from modules.diabetic_retinopathy.evaluation.frame_probe import silhouette
from modules.diabetic_retinopathy.training.foundation_features import Encoder
from modules.diabetic_retinopathy.training.frame_features import (
    METADATA,
    PREPROCESSING,
    ROOT,
    encoder,
)
from modules.diabetic_retinopathy.training.multisource_data import CACHE, OUTPUT, second
from modules.diabetic_retinopathy.training.train_grl import save_result

REV = "3eeccdd1f2cbe17e9129fed2a7a9fe455cf39346"
SHA = "9f2732610116c138f549375934ce54ab7fd0ad2b75742e6b511d9097a5e5ffae"
OPTIONS = [
    "A: No DR",
    "B: Mild DR",
    "C: Moderate DR",
    "D: Severe DR",
    "E: Proliferative DR",
]
TARGETS = ("messidor2", "ddr")


def records(target, download):
    if target == "ddr":
        for filename, grade in ddr_sample.manifest():
            yield (ddr_sample.LOCAL / "test" / filename).read_bytes(), grade
        return
    import pyarrow.parquet as pq

    path = ROOT / "data/external/messidor2/test.parquet"
    if download and not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        torch.hub.download_url_to_file(
            f"https://huggingface.co/datasets/OctoMed/Messidor2/resolve/{REV}/data/test-00000-of-00001.parquet",
            str(path),
            hash_prefix=SHA,
        )
    if idrid.checkpoint_digest(path) != SHA:
        raise ValueError("Wrong Messidor-2 archive")
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=8, columns=["image", "options", "answer"]
    ):
        for row in batch.to_pylist():
            if row["options"] != OPTIONS:
                raise ValueError("Wrong Messidor-2 label order")
            yield row["image"]["bytes"], OPTIONS.index(row["answer"])


def screen(keys, y, sources):
    exact = {h for h, _ in sources}
    phashes = [p for _, p in sources]
    keep = np.ones(len(y), bool)
    groups = {}
    for i, (h, _) in enumerate(keys):
        groups.setdefault(h, []).append(i)
        if h in exact:
            keep[i] = False
    for group in groups.values():
        keep[group if len(set(y[group])) > 1 else group[1:]] = False
    flagged = np.zeros(len(y), bool)
    within = cross = 0
    for i in np.flatnonzero(keep):
        p = keys[i][1]
        hits = sum((p ^ q).bit_count() <= 4 for q in phashes)
        if hits:
            cross += hits
            flagged[i] = True
        for j in np.flatnonzero(keep[:i]):
            if (p ^ keys[j][1]).bit_count() <= 4:
                within += 1
                flagged[[i, j]] = True
    return (
        keep,
        ~flagged[keep],
        {
            "exact_source_rows": sum(h in exact for h, _ in keys),
            "exact_target_groups": sum(len(g) > 1 for g in groups.values()),
            "phash_within": within,
            "phash_cross": cross,
            "flagged": int(flagged.sum()),
        },
    )


def cohort(target, download):
    images, labels, keys = [], [], []
    digest = hashlib.sha256()
    for raw, grade in records(target, download):
        with Image.open(BytesIO(raw)) as image:
            im = image.convert("RGB").resize((224, 224), Image.Resampling.LANCZOS)
        images.append(np.asarray(im))
        labels.append(grade)
        keys.append(idrid.fingerprints(im))
        digest.update(hashlib.sha256(raw).digest() + bytes([grade]))
    y = np.array(labels)
    expected = [204, 54, 70, 15, 7] if target == "messidor2" else [50] * 5
    if np.bincount(y).tolist() != expected:
        raise ValueError("Changed target distribution")
    manifest = pd.read_csv(
        METADATA, usecols=["rgb_sha256", "phash"], dtype={"phash": str}
    )
    sources = (
        list(
            zip(manifest.rgb_sha256, [int(h, 16) for h in manifest.phash], strict=True)
        )
        + second()["keys"]
    )
    keep, unflagged, info = screen(keys, y, sources)
    info.update(
        target=target,
        revision=REV if target == "messidor2" else ddr_sample.REVISION,
        source_rows=len(sources),
        raw_grades=expected,
        clean_grades=np.bincount(y[keep], minlength=5).tolist(),
        sensitivity_grades=np.bincount(y[keep][unflagged], minlength=5).tolist(),
        resize=idrid.RESIZE,
        ordered_sha256=digest.hexdigest(),
    )
    return np.stack(images)[keep], y[keep], unflagged, info


@torch.no_grad()
def prepare(target, download):
    images, y, unflagged, info = cohort(target, download)
    print(info, flush=True)
    path = OUTPUT / f"{target}_audit.json"
    if path.exists() and info != json.loads(path.read_text(encoding="utf-8")):
        raise ValueError("Target fingerprint changed")
    width = torch.tensor([silhouette(im, 25)[0][2] for im in images])
    mean, std = [torch.tensor(PREPROCESSING[k]) for k in ("mean", "std")]
    for name in ("resnet50", "dinov3"):
        model = encoder() if name == "resnet50" else Encoder(name)
        features = []
        for batch in torch.from_numpy(images).split(16):
            x = (batch.float() / 255 - mean) / std
            features.append(model(x.permute(0, 3, 1, 2)))
        torch.save(
            {
                "key": idrid.cache_key(name, info),
                "x": torch.cat(features),
                "width": width,
                "y": torch.tensor(y),
                "sensitivity": torch.tensor(unflagged),
            },
            CACHE / f"{target}_{name}.pt",
        )
        print(target, name, flush=True)
    save_result(path.name, info, directory=OUTPUT)


def load(target):
    info = json.loads((OUTPUT / f"{target}_audit.json").read_text(encoding="utf-8"))
    inputs = {}
    for name in ("resnet50", "dinov3"):
        row = torch.load(
            CACHE / f"{target}_{name}.pt", map_location="cpu", weights_only=True
        )
        x = row["x"]
        if (
            row["key"] != idrid.cache_key(name, info)
            or not torch.isfinite(x).all()
            or x.shape
            != (sum(info["clean_grades"]), 2048 if name == "resnet50" else 768)
            or torch.bincount(row["y"], minlength=5).tolist() != info["clean_grades"]
            or torch.bincount(row["y"][row["sensitivity"]], minlength=5).tolist()
            != info["sensitivity_grades"]
        ):
            raise ValueError("Invalid target features")
        if name == "resnet50":
            inputs[name] = x
            meta = [row[k] for k in ("y", "width", "sensitivity")]
        else:
            if any(
                not torch.equal(v, row[k])
                for v, k in zip(meta, ("y", "width", "sensitivity"), strict=True)
            ):
                raise ValueError("Target order mismatch")
            inputs["dinov3_cls"] = x.chunk(2, 1)[0].contiguous()
    return info, inputs, meta[0].numpy(), meta[1], meta[2].numpy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--targets", nargs="+", choices=TARGETS, default=TARGETS)
    args = parser.parse_args()
    torch.set_num_threads(4)
    for target in args.targets:
        prepare(target, args.download)
