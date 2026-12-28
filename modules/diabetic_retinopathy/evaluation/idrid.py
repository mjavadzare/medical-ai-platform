"""Verify the pinned IDRiD grading mirror and cache local, unlabeled embeddings."""

import argparse
import hashlib
import json
from io import BytesIO

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.fft import dctn

from modules.diabetic_retinopathy.inference.preprocessing import checkpoint_digest
from modules.diabetic_retinopathy.training.foundation_features import (
    MODELS,
    TIMM,
    Encoder,
)
from modules.diabetic_retinopathy.training.frame_features import (
    DIGEST,
    METADATA,
    PREPROCESSING,
    ROOT,
    encoder,
)

LOCAL = ROOT / "data/external/idrid"
OUTPUT = ROOT / "reports/external/idrid"
REVISION = "6dc04fe342e1051f1e289a7d902359b4140d50e8"
FILES = {
    "train": [
        "train-00000-of-00001-d81b05cdbfbe95cd.parquet",
        "80ed3450b393fd8817069d8facfa5e68057a9571f7bd5caa9287c6ba3a536a08",
    ],
    "test": [
        "test-00000-of-00001-3eaaa0286c6f240e.parquet",
        "f847da676c5fd8f9a8ec6bf4d5d1a6272c6861478b1db19dfe809ac5d77497c7",
    ],
}
LABELS = ["a_noDR", "b_mildDR", "c_moderateDR", "d_severeDR", "e_proDR"]
COUNTS = {"train": [134, 20, 136, 74, 49], "test": [34, 5, 32, 19, 13]}
BACKBONES = ("resnet50", *MODELS)
RESIZE = "full-frame-lanczos-224-v1"


def read_source(split, download):
    import pyarrow.parquet as pq

    filename, digest = FILES[split]
    path = LOCAL / filename
    if download and not path.exists():
        LOCAL.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/amin-nejad/idrid-disease-grading/resolve/{REVISION}/data/{filename}"
        torch.hub.download_url_to_file(url, str(path), hash_prefix=digest)
    if checkpoint_digest(path) != digest:
        raise ValueError(f"Unexpected {split} archive")
    source = pq.ParquetFile(path)
    metadata = json.loads(source.schema_arrow.metadata[b"huggingface"])
    if metadata["info"]["features"]["label"]["names"] != LABELS:
        raise ValueError("Unexpected grade mapping")
    for batch in source.iter_batches(batch_size=8):
        for row in batch.to_pylist():
            with Image.open(BytesIO(row["image"]["bytes"])) as im:
                if im.size != (4288, 2848) or im.format != "JPEG":
                    raise ValueError("Unexpected image dimensions or format")
                rgb = im.convert("RGB").resize((224, 224), Image.Resampling.LANCZOS)
            yield rgb, row["label"]


def fingerprints(image):
    digest = hashlib.sha256(image.tobytes()).hexdigest()
    gray = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    low = dctn(np.asarray(gray, dtype=float))[:8, :8]
    return digest, int.from_bytes(np.packbits(low > np.median(low)).tobytes(), "big")


def candidate_pairs(left, right=None):
    return sum(
        (a ^ b).bit_count() <= 4
        for i, a in enumerate(left)
        for b in (left[:i] if right is None else right)
    )


def audit(images, manifest):
    rgb, perceptual = zip(*(fingerprints(im) for im in images), strict=True)
    if len(set(rgb)) != len(images) or set(rgb).intersection(manifest.rgb_sha256):
        raise ValueError("Exact input duplicate")
    previous = [int(h, 16) for h in manifest.phash]
    return {
        "exact_within_clean": 0,
        "exact_cross": 0,
        "phash_within_clean": candidate_pairs(perceptual),
        "phash_clean_vs_aptos": candidate_pairs(perceptual, previous),
        "aptos_rows": len(manifest),
        "ordered_rgb_sha256": hashlib.sha256("".join(rgb).encode()).hexdigest(),
    }


def representatives(images, grades, parts):
    """Keep the first of concordant copies and no members of conflicts."""
    groups = {}
    for i, image in enumerate(images):
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        groups.setdefault(digest, []).append(i)
    keep = np.ones(len(images), dtype=bool)
    duplicates = []
    for indices in groups.values():
        if len(indices) < 2:
            continue
        labels = [grades[i] for i in indices]
        conflict = len(set(labels)) > 1
        keep[indices if conflict else indices[1:]] = False
        duplicates.append(
            {
                "parts": [parts[i] for i in indices],
                "grades": labels,
                "excluded": len(indices) if conflict else len(indices) - 1,
            }
        )
    return keep, duplicates


def cohort(download=False):
    images, grades, parts = [], [], []
    for split in FILES:
        rgb, labels = zip(*read_source(split, download), strict=True)
        if np.bincount(labels, minlength=5).tolist() != COUNTS[split]:
            raise ValueError("Grade count mismatch")
        images.extend(rgb)
        grades.extend(labels)
        parts.extend([split] * len(labels))
    keep, duplicates = representatives(images, grades, parts)
    signatures = sorted(
        sorted(zip(d["parts"], d["grades"], strict=True)) for d in duplicates
    )
    expected = [
        [("train", a), ("train", b)]
        for a, b in ((1, 1), (1, 2), (2, 2), (2, 2), (3, 4))
    ]
    expected.append([("test", 3), ("train", 0)])
    if signatures != sorted(expected) or keep.sum() != 507:
        raise ValueError("Unreviewed duplicate pattern")
    info = audit(
        [image for image, ok in zip(images, keep, strict=True) if ok],
        pd.read_csv(METADATA, dtype={"phash": str}, usecols=["phash", "rgb_sha256"]),
    )
    info.update(
        revision=REVISION,
        files=FILES,
        grades=COUNTS,
        resize=RESIZE,
        n=len(images),
        duplicate_groups=duplicates,
        clean_n=int(keep.sum()),
        clean_grades=np.bincount(np.array(grades)[keep], minlength=5).tolist(),
        all_rgb_sha256=hashlib.sha256(
            b"".join(im.tobytes() for im in images)
        ).hexdigest(),
    )
    return (
        info,
        np.stack([np.asarray(im) for im in images]),
        np.array(grades),
        np.array(parts),
        keep,
    )


def cache_key(name, info):
    return {
        "source": info,
        "backbone": name,
        "preprocessing": PREPROCESSING,
        "weights": DIGEST if name == "resnet50" else MODELS[name]["weights"],
        "timm": None if name == "resnet50" else TIMM,
    }


def load(name, info):
    data = torch.load(LOCAL / f"{name}.pt", map_location="cpu", weights_only=True)
    width = (
        2048
        if name == "resnet50"
        else MODELS[name]["width"] * (2 if MODELS[name]["prefix"] else 1)
    )
    x = data["x"]
    if (
        data["key"] != cache_key(name, info)
        or x.shape != (info["n"], width)
        or x.dtype != torch.float32
        or not torch.isfinite(x).all()
    ):
        raise ValueError("Stale IDRiD features")
    return x


@torch.no_grad()
def extract(info, images):
    torch.set_num_threads(4)
    mean, std = [torch.tensor(PREPROCESSING[k]) for k in ("mean", "std")]
    for name in BACKBONES:
        path = LOCAL / f"{name}.pt"
        if not path.exists():
            model = encoder() if name == "resnet50" else Encoder(name)
            features = []
            for part in torch.from_numpy(images).split(16):
                batch = (part.float() / 255 - mean) / std
                features.append(model(batch.permute(0, 3, 1, 2)))
            tmp = path.with_suffix(".tmp")
            torch.save({"key": cache_key(name, info), "x": torch.cat(features)}, tmp)
            tmp.replace(path)
        print(name, load(name, info).shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--extract", action="store_true")
    args = parser.parse_args()
    info, images, _, _, _ = cohort(args.download)
    print(info, flush=True)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    (OUTPUT / "audit.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8"
    )
    if args.extract:
        extract(info, images)
