"""Match original IDRiD annotations to a 512-pixel regional feature grid."""

import hashlib
from io import BytesIO

import numpy as np
import torch
from PIL import Image

from modules.diabetic_retinopathy.training import lesion_masks as masks
from modules.diabetic_retinopathy.training import lesion_regions as regions
from modules.diabetic_retinopathy.training import oof
from modules.diabetic_retinopathy.training.train_grl import save_result

LABELS = ("MA", "HE", "EX", "SE")
CACHE = regions.CACHE.parent / "explicit_lesions"
OUTPUT = regions.OUTPUT.parent / "explicit_lesions"


def occupancy(mask):
    h, w = mask.shape
    if h % 8 or w % 8:
        raise ValueError("Unaligned grid")
    return mask.reshape(8, h // 8, 8, w // 8).max((1, 3)).reshape(-1) > 0


def decode(row):
    raw = row["image"]["bytes"]
    key, x, _ = regions.extract(raw)
    with Image.open(BytesIO(raw)) as im:
        size = im.size
    if size != (4288, 2848):
        raise ValueError("Unexpected image")
    targets = []
    for label in LABELS:
        with Image.open(BytesIO(row["mask_" + label]["bytes"])) as mask:
            if mask.size != size or mask.mode != "L":
                raise ValueError("Unexpected annotation")
            y = occupancy(np.asarray(mask))
            if y.any() != (label in row["lesion_types"]):
                raise ValueError("Annotation metadata mismatch")
            targets.append(y)
    return row["image_id"], key, x[1], np.stack(targets, 1)


def inventory():
    """Screen against entire pre-filter queues, including discarded patients."""
    banks = {}
    for site, count in (("eyepacs", 5000), ("tianjin", 1070), ("odir", 3356)):
        keys = []
        rows = regions.read_rows(site)
        for offset in range(0, count, 80):
            tile = torch.load(
                regions.CACHE / f"tiles_{site}_{offset}.pt",
                weights_only=True,
                map_location="cpu",
            )
            photos = []
            for _, pair in regions.islice(rows, 40):
                photos.extend(hashlib.sha256(raw).hexdigest() for raw in pair)
            if tile["key"] != (regions.CONFIG, photos) or len(photos) != len(
                tile["keys"]
            ):
                raise ValueError("Changed screening inventory")
            keys.extend(tile["keys"])
        if len(keys) != count or next(rows, None) is not None:
            raise ValueError("Incomplete screening")
        banks[site] = keys
    banks["train"] = [
        regions.idrid.fingerprints(regions.deepdrid.rgb(raw))
        for _, files in regions.read_rows("train")
        for raw in files
    ]
    return banks


def prepare():
    import pyarrow.parquet as pq

    regions.cv2.setNumThreads(1)
    CACHE.mkdir(parents=True, exist_ok=True)
    datasets = {}
    seen = set()
    with regions.ThreadPoolExecutor(3) as pool:
        for split in masks.FILES:
            rows = []
            for path, sha in masks.files(split):
                masks.verify(path, sha)
                for batch in pq.ParquetFile(path).iter_batches(3):
                    rows.extend(pool.map(decode, batch.to_pylist()))
                print(path.name, flush=True)
            for name, key, x, y in rows:
                if name in seen:
                    raise ValueError("Repeated ID")
                seen.add(name)
            datasets[split] = rows
    if len(seen) != 81:
        raise ValueError("Incomplete mask data")
    banks = inventory()
    banks["test"] = [r[1] for r in datasets["test"]]
    audit = {"revision": masks.REV, "labels": list(LABELS), "splits": {}}
    for split, rows in datasets.items():
        refs = {k: v for k, v in banks.items() if split == "train" or k != "test"}
        _, keep, counts = regions.deepdrid.screen(
            [r[1] for r in rows], np.arange(len(rows)), refs, include_internal=False
        )
        entry = {
            k: torch.from_numpy(np.stack([r[i] for r in rows])[keep])
            for k, i in (("x", 2), ("y", 3))
        }
        audit["splits"][split] = {
            "total": len(rows),
            "retained": int(keep.sum()),
            "screen": counts,
            "hashes": {k: oof.digest(v) for k, v in entry.items()},
            "positive_tiles": entry["y"].sum((0, 1)).tolist(),
        }
        torch.save(entry, CACHE / (split + ".pt"))
    save_result("masks.json", audit, directory=OUTPUT)


def load(split):
    audit = oof.study.read(OUTPUT / "masks.json")
    entry = torch.load(CACHE / (split + ".pt"), weights_only=True, map_location="cpu")
    if (
        audit["revision"] != masks.REV
        or audit["labels"] != list(LABELS)
        or audit["splits"][split]["hashes"]
        != {k: oof.digest(v) for k, v in entry.items()}
    ):
        raise ValueError("Changed mask bank")
    return entry


if __name__ == "__main__":
    prepare()
