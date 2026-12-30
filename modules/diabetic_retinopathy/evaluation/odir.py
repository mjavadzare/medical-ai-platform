"""Pair ODIR photographs and derive conservative, keyword-only severity proxies."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch

from modules.diabetic_retinopathy.evaluation import (
    deepdrid,
    idrid,
    ood_data,
    patient_data,
    tianjin,
)
from modules.diabetic_retinopathy.training import multiview_data as data
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training.train_grl import save_result

ROOT = Path("data/external/odir")
OUTPUT = data.OUTPUT.parent / "dro_defer"
CACHE = data.CACHE.parent / "dro_defer" / "odir.pt"
FILES = {
    "train.parquet": (
        "https://huggingface.co/datasets/bumbledeep/odir/resolve/dbae310f711abdd1d6429e8aebe344247728c2c4/data/train-00000-of-00001.parquet",
        "336759f83439b3991c07701c03f02d5ddba5358fa537d9aa26ee16a1ac12909b",
    ),
    "full_df.csv": (
        "https://raw.githubusercontent.com/dduwa/ocular-disease-recognition/134da6f8db23bca02a7138f9bd82c1ae310fabb2/dataset/full_df.csv",
        "3bb34a50bfe369df15dcd76edc2fd795e913d888b68072674629a06fd28d0b24",
    ),
}
GRADES = {
    "normal fundus": 0,
    "mild nonproliferative retinopathy": 1,
    "moderate non proliferative retinopathy": 2,
    "severe nonproliferative retinopathy": 3,
    "proliferative diabetic retinopathy": 4,
    "severe proliferative diabetic retinopathy": 4,
}
KEY = {
    "prior": tianjin.KEY,
    "files": {k: v[1] for k, v in FILES.items()},
    "mapping": GRADES,
}


def check_files(download):
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in FILES.items():
        path = ROOT / name
        if download and not path.exists():
            torch.hub.download_url_to_file(url, str(path), hash_prefix=expected)
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError("Unexpected ODIR release")


def select(metadata, photos):
    patients = {}
    for r, p in zip(metadata, photos, strict=True):
        pid = int(r["ID"])
        names = tuple(r[side + "-Fundus"] for side in ("Left", "Right"))
        grades = tuple(
            GRADES.get(r[side + "-Diagnostic Keywords"]) for side in ("Left", "Right")
        )
        name = r["filename"]
        identity = (pid, int(r["Patient Age"]), r["Patient Sex"].lower())
        if (
            identity != (p["patient_id"], p["age"], p["sex"])
            or name != p["image"]["path"]
            or names != (f"{pid}_left.jpg", f"{pid}_right.jpg")
            or name not in names
        ):
            raise ValueError("Image and metadata mismatch")
        info = (identity, names, grades, int(r["D"]))
        previous, pair = patients.setdefault(pid, (info, {}))
        if previous != info or name in pair:
            raise ValueError("Inconsistent bilateral record")
        pair[name] = p["image"]["bytes"] if None not in grades else None
    rows = []
    complete = 0
    for pid in sorted(patients):
        (_, names, grades, diabetes), pair = patients[pid]
        if len(pair) == 2:
            complete += 1
            if None not in grades and diabetes == int(max(grades) > 0):
                rows.append((grades, [pair[k] for k in names]))
    return rows, {"ids": len(patients), "complete": complete, "eligible": len(rows)}


def records(download=False):
    import pyarrow.parquet as pq

    check_files(download)
    file = pq.ParquetFile(ROOT / "train.parquet")
    photos = (
        p for batch in file.iter_batches(batch_size=128) for p in batch.to_pylist()
    )
    with (ROOT / "full_df.csv").open(encoding="utf8", newline="") as f:
        return select(csv.DictReader(f), photos)


def references():
    refs = tianjin.references()
    keys = []
    for _, pair in tianjin.src.records():
        for path, _, sha in pair:
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != sha:
                raise ValueError("Changed Tianjin image")
            keys.append(idrid.fingerprints(deepdrid.rgb(raw)))
    return {**refs, "tianjin": keys}


def load():
    audit = oof.study.read(OUTPUT / "audit.json")
    entry = torch.load(CACHE, weights_only=True, map_location="cpu")
    y = entry["grades"]
    if (
        audit["key"] != KEY
        or tianjin.verify(entry) != audit["hashes"]
        or data.counts(y) != audit["primary"]
        or data.counts(y[entry["strict"]]) != audit["strict"]
    ):
        raise ValueError("ODIR cache mismatch")
    return entry


@torch.no_grad()
def prepare(rows, inventory, refs):
    torch.set_num_threads(4)
    images = np.empty((len(rows) * 2, 224, 224, 3), dtype=np.uint8)
    keys = []
    for _, pair in rows:
        for raw in pair:
            im = deepdrid.rgb(raw)
            images[len(keys)] = np.asarray(im)
            keys.append(idrid.fingerprints(im))
    keep, strict, overlap = patient_data.screen(keys, 2, refs)
    y = torch.tensor([grades for grades, _ in rows])
    entry = {"grades": y[keep], "strict": torch.tensor(strict[keep])}
    audit = {
        "key": KEY,
        "inventory": inventory,
        "overlap": overlap,
        "before": data.counts(y),
        "primary": data.counts(y[keep]),
        "strict": data.counts(y[strict]),
    }
    print(audit["primary"], audit["strict"], flush=True)
    images = images[keep.repeat(2)]
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    for name in data.ENCODERS:
        model = ood_data.ff.Encoder(name)
        chunks = []
        for i in range(0, len(images), 128):
            chunks.append(ood_data.encode(model, images[i : i + 128], name))
            print(name, min(i + 128, len(images)), flush=True)
        entry[name] = torch.cat(chunks)
    audit["hashes"] = tianjin.verify(entry)
    torch.save(entry, CACHE)
    save_result("audit.json", audit, directory=OUTPUT)
    load()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    prepare(*records(parser.parse_args().download), references())
