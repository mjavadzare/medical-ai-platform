"""Pin the official training split and align patient, eye and view labels."""

import csv
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from io import StringIO

from modules.diabetic_retinopathy.evaluation import deepdrid_download as src

PREFIX = "regular_fundus_images/regular-fundus-training/"
CSV = "regular-fundus-training.csv"
CSV_SHA = "0f26db5cd2cf14939f6a96732a7e9e5aef243ae70a29e099e678d412cb4c47b6"
LIST_SHA = "6e2390310f1b7b6a07219236db44f78e5e7784e02b12b645874c034d007b790a"
LOCAL = src.LOCAL / "train"
FIELDS = ("l1", "l2", "r1", "r2")


def groups(raw):
    patients = {}
    for row in csv.DictReader(StringIO(raw.decode("utf-8-sig"))):
        name = row["image_id"]
        match = re.fullmatch(r"([0-9]+)_([lr][1-4])", name)
        if not match or match[1] != row["patient_id"]:
            raise ValueError("Patient mismatch")
        pid, view = int(match[1]), match[2]
        fields = patients.setdefault(pid, {})
        if view in fields:
            raise ValueError("Duplicate view")
        side = "left" if view[0] == "l" else "right"
        grade = row[side + "_eye_DR_Level"]
        fields[view] = (name, grade, int(row["patient_DR_Level"]))
    kept = {}
    for pid, fields in sorted(patients.items()):
        if len(fields) != 4:
            raise ValueError("Incomplete records")
        if set(fields) != set(FIELDS):
            continue
        names, y, patient = zip(*(fields[k] for k in FIELDS), strict=True)
        y = tuple(map(int, y))
        if (
            any(g not in range(5) for g in y)
            or y[0] != y[1]
            or y[2] != y[3]
            or set(patient) != {max(y)}
        ):
            raise ValueError("Inconsistent eye or patient grade")
        kept[pid] = (names, (y[0], y[2]))
    return kept, len(patients) - len(kept)


def manifest():
    raw = (LOCAL / CSV).read_bytes()
    inventory = (LOCAL / "images.txt").read_bytes()
    if (
        hashlib.sha256(raw).hexdigest() != CSV_SHA
        or hashlib.sha256(inventory).hexdigest() != LIST_SHA
    ):
        raise ValueError("Unexpected training metadata")
    entries = dict(line.split() for line in inventory.decode().splitlines())
    rows, skipped = groups(raw)
    if len(rows) != 296 or skipped != 4 or len(entries) != 1200:
        raise ValueError("Changed training inventory")
    if set(rows) & {r[1] for r in src.manifest()}:
        raise ValueError("Patient overlap")
    files = {}
    for pid, (names, _) in rows.items():
        for name in names:
            path = PREFIX + f"Images/{pid}/{name}.jpg"
            files[name] = (path, entries[path])
    return rows, files


def download():
    LOCAL.mkdir(parents=True, exist_ok=True)
    if not (LOCAL / CSV).exists():
        (LOCAL / CSV).write_bytes(src.fetch(src.BASE + PREFIX + CSV))
    if not (LOCAL / "images.txt").exists():
        tree = json.loads(src.fetch(src.TREE))
        lines = [
            r["path"] + " " + r["sha"]
            for r in tree["tree"]
            if r["path"].startswith(PREFIX + "Images/") and r["path"].endswith(".jpg")
        ]
        (LOCAL / "images.txt").write_bytes("\n".join(lines).encode())
    _, files = manifest()

    def get(name):
        path, expected = files[name]
        dest = LOCAL / (name + ".jpg")
        raw = dest.read_bytes() if dest.exists() else src.fetch(src.BASE + path)
        src.check_image(raw, expected)
        if not dest.exists():
            tmp = dest.with_suffix(".partial")
            tmp.write_bytes(raw)
            tmp.replace(dest)

    with ThreadPoolExecutor(max_workers=6) as pool:
        for n, _ in enumerate(pool.map(get, files), 1):
            if n % 100 == 0 or n == len(files):
                print(n, "verified", flush=True)


if __name__ == "__main__":
    download()
