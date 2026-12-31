"""Pinned IDRiD lesion segmentation mirror. Local raw files only."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("data/external/idrid/segmentation")
REV = "ef42758f47852cdd7492bbf092cd6d6fccedabe8"
FILES = {
    "train": [
        "d1346f704b62d8aa465559089f0b59411a960b260d8e9ea52ef3bf1aa0828a8f",
        "5a390824cbf885968ba9a296e63e188d7f6ee3049a06f3bc807dd50ef0c3fedb",
        "99fca9f700b62ed7dee4b60eda9a38ec5e1fededd9899493892d1930cb9d41af",
        "8d76a1b448e60bd2618259f6ce258fae7fc182bb1cce124e04429df0192e838d",
    ],
    "test": [
        "f047e0abea774276269efe310a5e797c5917fc4c7052626a101db1c85cdcdc5a",
        "78fdadd74036ff88cf3466f45b6d1330157da2670b460f07d7c13ac8a5246a74",
    ],
}


def files(split):
    for i, sha in enumerate(FILES[split]):
        yield ROOT / f"{split}-{i:05d}-of-{len(FILES[split]):05d}.parquet", sha


def verify(path, sha):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError("IDRiD segmentation checksum mismatch")


def fetch(pair):
    import requests

    path, sha = pair
    if not path.exists():
        url = f"https://huggingface.co/datasets/MedOtter/IDRiD/resolve/{REV}/data/{path.name}"
        temp = path.with_suffix(".part")
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with temp.open("wb") as out:
                for chunk in r.iter_content(1024**2):
                    out.write(chunk)
        verify(temp, sha)
        temp.replace(path)
    verify(path, sha)
    print(path.name, flush=True)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch, [p for split in FILES for p in files(split)]))
