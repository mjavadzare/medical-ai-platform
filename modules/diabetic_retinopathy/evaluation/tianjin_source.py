"""Fetch only complete baseline pairs from the pinned research release."""

import csv
import hashlib
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

ROOT = Path("data/external/tianjin")
DATASET = "usama10/retinal-dr-longitudinal"
REV = "d6e13e91dae69f3080259afd478db92412c7f32d"
BASE = f"https://huggingface.co/datasets/{DATASET}/resolve/{REV}/"
LABELS = "7d293d6ea747cde4f1a3cbe76b558b3045368045d45b3d0c9908678f9b18223d"
MANIFEST = "b2ae3c5e5f7c291d00d0e9cea862c45325e2cd8d23e07b758315be1063ac9b4e"


def fetch(path, key, digest):
    import requests

    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
        return
    for attempt in range(6):
        try:
            r = requests.get(BASE + quote(key), timeout=60)
            r.raise_for_status()
            if hashlib.sha256(r.content).hexdigest() != digest:
                raise ValueError("Content mismatch")
            path.write_bytes(r.content)
            return
        except requests.RequestException:
            if attempt == 5:
                raise RuntimeError("Retry the interrupted download") from None
            time.sleep(2**attempt)


def select(rows, manifest):
    labels = {}
    for row in rows:
        if row[0] in labels:
            raise ValueError("Duplicate ID")
        labels[row[0]] = row[3:6]
    pairs = defaultdict(list)
    for r in manifest:
        pid = int(r["patient_id"])
        path = r["baseline_path"]
        if pid not in labels or int(path.split("/")[1]) != pid:
            raise ValueError("Unmatched folder")
        pairs[pid].append(path)
    for pid, files in sorted(pairs.items()):
        if len(files) != len(set(files)) or len(files) > 2:
            raise ValueError("Ambiguous baseline")
        a, b, worst = labels[pid]
        if len(files) == 2 and a in range(1, 6) and b in range(1, 6):
            if max(a, b) != worst:
                raise ValueError("Grade mismatch")
            yield (a - 1, b - 1), sorted(files)


def records(download=False):
    import openpyxl
    import requests

    ROOT.mkdir(parents=True, exist_ok=True)
    index = ROOT / "index.json"
    if download and not index.exists():
        r = requests.get(
            f"https://huggingface.co/api/datasets/{DATASET}/revision/{REV}?blobs=true",
            timeout=90,
        )
        r.raise_for_status()
        index.write_bytes(r.content)
    meta = json.loads(index.read_bytes())
    if meta["sha"] != REV:
        raise ValueError("Wrong release")
    lookup = {
        r["rfilename"]: r["lfs"]["sha256"] for r in meta["siblings"] if "lfs" in r
    }
    for filename, key, digest in [
        ("labels.xlsx", "Organized_Data of Patients.xlsx", LABELS),
        ("manifest.csv", "corrected_manifest.csv", MANIFEST),
    ]:
        path = ROOT / filename
        if download:
            fetch(path, key, digest)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Wrong metadata")
    book = openpyxl.load_workbook(ROOT / "labels.xlsx", read_only=True)
    try:
        with (ROOT / "manifest.csv").open(encoding="utf8") as f:
            for grades, files in select(
                list(book["Baseline"].values)[1:], csv.DictReader(f)
            ):
                yield (
                    grades,
                    [(ROOT / (lookup[k] + ".jpg"), k, lookup[k]) for k in files],
                )
    finally:
        book.close()


def main():
    jobs = [job for _, pair in records(True) for job in pair]
    print(len(jobs), "baseline images", flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i, _ in enumerate(pool.map(lambda job: fetch(*job), jobs), 1):
            if i % 100 == 0:
                print(i, flush=True)


if __name__ == "__main__":
    main()
