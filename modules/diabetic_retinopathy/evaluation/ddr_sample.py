"""Download a fixed grade-balanced DDR test sample for secondary analysis."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import sleep
from urllib.request import urlopen

from modules.diabetic_retinopathy.training.frame_features import ROOT

REVISION = "50541319cfcdc963e3edc8b15508bc822d6b3ab5"
BASE = f"https://huggingface.co/datasets/ctmedtech/DDR-dataset/resolve/{REVISION}/DR_grading/"
LABEL_SHA = "195b400fe17bb2323f074904536eb9c9b3bdf77f867e1456c8f0caefabfdd328"
LOCAL = ROOT / "data/external/ddr"


def sample(raw, count=50):
    groups = [[] for _ in range(5)]
    seen = set()
    for line in raw.decode().splitlines():
        name, label = line.split()
        if (
            Path(name).name != name
            or name in seen
            or not name.endswith(".jpg")
            or label not in "012345"
            or len(label) != 1
        ):
            raise ValueError("Invalid DDR row")
        seen.add(name)
        if label != "5":
            groups[int(label)].append(name)
    if any(len(g) < count for g in groups):
        raise ValueError("Incomplete grade coverage")
    return [
        (name, k)
        for k, g in enumerate(groups)
        for name in sorted(g, key=lambda a: hashlib.sha256(a.encode()).digest())[:count]
    ]


def download(filename):
    path = LOCAL / filename
    if not path.exists():
        for attempt in range(4):
            try:
                with urlopen(BASE + filename, timeout=60) as response:
                    data = response.read()
                if filename.endswith(".jpg") and not data.startswith(b"\xff\xd8"):
                    raise ValueError("Invalid JPEG")
                tmp = path.with_suffix(".partial")
                tmp.write_bytes(data)
                tmp.replace(path)
                break
            except OSError:
                if attempt == 3:
                    raise
                sleep(3 * (attempt + 1))


def manifest():
    raw = (LOCAL / "test.txt").read_bytes()
    if hashlib.sha256(raw).hexdigest() != LABEL_SHA:
        raise ValueError("Test label manifest mismatch")
    return sample(raw)


if __name__ == "__main__":
    (LOCAL / "test").mkdir(parents=True, exist_ok=True)
    download("test.txt")
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, _ in enumerate(
            pool.map(download, ["test/" + name for name, _ in manifest()]), 1
        ):
            if i % 25 == 0:
                print(i, flush=True)
