"""Fetch only the pinned, labeled regular-fundus validation files."""

import csv
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from io import StringIO
from pathlib import Path
from time import sleep
from urllib.request import urlopen

REV = "56d8af71319803150d0e7b90533e0918c7bf85ee"
BASE = f"https://raw.githubusercontent.com/deepdrdoc/DeepDRiD/{REV}/"
TREE = f"https://api.github.com/repos/deepdrdoc/DeepDRiD/git/trees/{REV}?recursive=1"
PREFIX = "regular_fundus_images/regular-fundus-validation/"
CSV = "regular-fundus-validation.csv"
CSV_SHA = "54c2f11bf0647fe3cc64496cd83646ea4a4fdf0aab82b1cd4891ad998f220332"
LIST_SHA = "33ac859c70c6eb894f8fdc7b041f6345c95edd5aa8a7df18a8fe43a0629d361f"
LOCAL = Path(__file__).resolve().parents[3] / "data/external/deepdrid"


def labels(raw):
    rows = {}
    for row in csv.DictReader(StringIO(raw.decode("utf-8-sig"))):
        name = row["image_id"]
        match = re.fullmatch(r"([0-9]+)_([lr])[12]", name)
        if not match or match[1] != row["patient_id"] or name in rows:
            raise ValueError("Invalid patient or image ID")
        side = "left" if match[2] == "l" else "right"
        grade = row[side + "_eye_DR_Level"]
        if grade not in {"0", "1", "2", "3", "4"}:
            raise ValueError("Invalid eye grade")
        rows[name] = (int(match[1]), int(grade))
    for name, value in rows.items():
        if any(rows.get(name[:-1] + i) != value for i in "12"):
            raise ValueError("Missing view or inconsistent eye grade")
        if any(name.split("_")[0] + "_" + side + "1" not in rows for side in "lr"):
            raise ValueError("Incomplete patient")
    return dict(sorted(rows.items()))


def manifest():
    raw = (LOCAL / CSV).read_bytes()
    inventory = (LOCAL / "images.txt").read_bytes()
    if (
        hashlib.sha256(raw).hexdigest() != CSV_SHA
        or hashlib.sha256(inventory).hexdigest() != LIST_SHA
    ):
        raise ValueError("Unexpected DeepDRiD metadata")
    rows = labels(raw)
    entries = dict(line.split() for line in inventory.decode().splitlines())
    files = {
        name: PREFIX + f"Images/{pid}/{name}.jpg" for name, (pid, _) in rows.items()
    }
    if (
        len(rows) != 400
        or len({v[0] for v in rows.values()}) != 100
        or set(files.values()) != set(entries)
    ):
        raise ValueError("Different image inventory")
    return [(name, *rows[name], path, entries[path]) for name, path in files.items()]


def check_image(raw, expected):
    git_blob = b"blob " + str(len(raw)).encode() + b"\0" + raw
    if (
        not raw.startswith(b"\xff\xd8")
        or hashlib.sha1(git_blob).hexdigest() != expected
    ):
        raise ValueError("Invalid image or wrong git blob")


def fetch(url):
    for attempt in range(5):
        try:
            with urlopen(url, timeout=60) as response:
                return response.read()
        except (OSError, IncompleteRead):
            if attempt == 4:
                raise
            sleep(2**attempt)


def image(record):
    name, _, _, path, expected = record
    dest = LOCAL / (name + ".jpg")
    if dest.exists():
        check_image(dest.read_bytes(), expected)
        return
    raw = fetch(BASE + path)
    check_image(raw, expected)
    temp = dest.with_suffix(".partial")
    temp.write_bytes(raw)
    temp.replace(dest)


def download():
    LOCAL.mkdir(parents=True, exist_ok=True)
    if not (LOCAL / CSV).exists():
        (LOCAL / CSV).write_bytes(fetch(BASE + PREFIX + CSV))
    if not (LOCAL / "images.txt").exists():
        tree = json.loads(fetch(TREE))
        lines = [
            r["path"] + " " + r["sha"]
            for r in tree["tree"]
            if r["path"].startswith(PREFIX + "Images/") and r["path"].endswith(".jpg")
        ]
        (LOCAL / "images.txt").write_bytes("\n".join(lines).encode())
    with ThreadPoolExecutor(max_workers=6) as pool:
        for n, _ in enumerate(pool.map(image, manifest()), 1):
            if n % 50 == 0:
                print(n, "verified", flush=True)


if __name__ == "__main__":
    download()
