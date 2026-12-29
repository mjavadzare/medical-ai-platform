"""Read only uncropped EyePACS images and the official MFIDDR examples."""

import csv
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from time import sleep
from urllib.request import Request, urlopen
from zipfile import ZipFile

from modules.diabetic_retinopathy.evaluation import deepdrid_download as src

EYE = src.LOCAL.parent / "eyepacs"
MF = src.LOCAL.parent / "mfiddr"
URL = "https://www.kaggle.com/api/v1/datasets/download/tanlikesmath/diabetic-retinopathy-resized?datasetVersionNumber=7"
SIZE, END, TAIL = 7785957896, 1294582586, 7777220096
STEP = 16 * 1024**2
TAIL_SHA = "ef1ccc98f4e1afcdc98a80093b855a402811668d93ced819ebd0bee4802ddb76"
REV = "801aba2db3daf084345833886a2d036207d5ce6f"
TREE_SHA = "6500b8598f243284ea50118a17bc4676edff3470f63fabb2f460b0b3692ffb28"
BASE = f"https://raw.githubusercontent.com/mfiddr/MFIDDR/{REV}/"
SIDES = ("left", "right")


def fetch_range(bounds):
    start, stop = bounds
    dest = EYE / ("tail" if start == TAIL else str(start))
    if dest.exists() and dest.stat().st_size == stop - start:
        return
    span = f"{start}-{stop - 1}"
    req = Request(URL, headers={"Range": "bytes=" + span})
    for attempt in range(6):
        try:
            with urlopen(req, timeout=90) as response:
                if (
                    response.status != 206
                    or response.headers["Content-Range"] != f"bytes {span}/{SIZE}"
                ):
                    raise ValueError("Unexpected archive range")
                raw = response.read()
            if len(raw) != stop - start:
                raise OSError("Incomplete range")
            dest.write_bytes(raw)
            return
        except OSError:
            if attempt == 5:
                raise
            sleep(attempt + 1)


class Archive:
    """Seekable ZIP view with a hole for the unused cropped images."""

    def __init__(self):
        self.pos = 0
        self.tail = (EYE / "tail").read_bytes()
        if hashlib.sha256(self.tail).hexdigest() != TAIL_SHA:
            raise ValueError("Changed EyePACS labels or ZIP directory")

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, SIZE)[whence] + offset
        if self.pos < 0:
            raise OSError("Invalid offset")
        return self.pos

    def read(self, n=-1):
        stop = SIZE if n < 0 else min(self.pos + n, SIZE)
        raw = bytearray()
        while self.pos < stop:
            if self.pos >= TAIL:
                raw.extend(self.tail[self.pos - TAIL : stop - TAIL])
                self.pos = stop
            elif self.pos < END:
                start = self.pos // STEP * STEP
                count = min(stop, END, start + STEP) - self.pos
                with (EYE / str(start)).open("rb") as f:
                    f.seek(self.pos - start)
                    block = f.read(count)
                if len(block) != count:
                    raise ValueError("Truncated EyePACS block")
                raw.extend(block)
                self.pos += count
            else:
                raise ValueError("Cropped images excluded")
        return bytes(raw)


def pairs(raw):
    records = {}
    for row in csv.DictReader(StringIO(raw.decode("utf-8-sig"))):
        m = re.fullmatch(r"([1-9][0-9]*)_(left|right)", row["image"])
        if not m or row["level"] not in set("01234"):
            raise ValueError("Invalid EyePACS label")
        eyes = records.setdefault(m[1], {})
        if m[2] in eyes:
            raise ValueError("Duplicate eye")
        eyes[m[2]] = int(row["level"])
    if not records or any(set(r) != set(SIDES) for r in records.values()):
        raise ValueError("Incomplete bilateral records")
    order = sorted(
        records, key=lambda pid: hashlib.sha256(f"eyepacs-42-{pid}".encode()).digest()
    )
    return [(pid, tuple(records[pid][s] for s in SIDES)) for pid in order]


def eyepacs():
    with ZipFile(Archive()) as z:
        rows = pairs(z.read("trainLabels.csv"))
        if len(rows) != 17563:
            raise ValueError("Changed EyePACS cohort")
        for pid, y in rows[:2500]:
            yield (
                y,
                [
                    z.read(f"resized_train/resized_train/{pid}_{side}.jpeg")
                    for side in SIDES
                ],
            )


def inventory(download):
    path = MF / "inventory.txt"
    if download and not path.exists():
        tree = json.loads(
            src.fetch(
                f"https://api.github.com/repos/mfiddr/MFIDDR/git/trees/{REV}?recursive=1"
            )
        )
        lines = sorted(
            r["path"] + " " + r["sha"]
            for r in tree["tree"]
            if r["path"].startswith("sample/") and r["path"].endswith((".jpg", ".csv"))
        )
        path.write_bytes("\n".join(lines).encode())
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TREE_SHA:
        raise ValueError("Changed MFIDDR sample")
    return dict(line.split() for line in raw.decode().splitlines())


def mfiddr(download=False):
    if download:
        MF.mkdir(parents=True, exist_ok=True)
    files = inventory(download)

    def get(path):
        dest = MF / path
        raw = (
            src.fetch(BASE + path)
            if download and not dest.exists()
            else dest.read_bytes()
        )
        blob = b"blob " + str(len(raw)).encode() + b"\0" + raw
        if hashlib.sha1(blob).hexdigest() != files[path]:
            raise ValueError("Changed MFIDDR file")
        if download and not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
        return raw

    people = {}
    for split in ("train", "test"):
        raw = get(f"sample/{split}_fourpic_label.csv")
        for row in csv.DictReader(StringIO(raw.decode("utf-8-sig"))):
            prefix = f"sample/{split}-examples/"
            names = [prefix + row[f"id{i}"] + ".jpg" for i in (1, 2)]
            if not any(name in files for name in names):
                continue
            pid, side = row["id"].rsplit("_", 1)
            eyes = people.setdefault(pid, {})
            if (
                side not in SIDES
                or side in eyes
                or row["level"] not in set("01234")
                or any(
                    name not in files or not name.startswith(prefix + row["id"] + "_")
                    for name in names
                )
                or names[0] == names[1]
            ):
                raise ValueError("Invalid MFIDDR eye")
            eyes[side] = (int(row["level"]), names)
    if len(people) != 12 or any(set(r) != set(SIDES) for r in people.values()):
        raise ValueError("Incomplete MFIDDR sample")
    names = [
        name for pid in sorted(people) for s in SIDES for name in people[pid][s][1]
    ]
    if len(set(names)) != 48:
        raise ValueError("Repeated MFIDDR field")
    with ThreadPoolExecutor(max_workers=5) as pool:
        images = list(pool.map(get, names))
    for i, pid in enumerate(sorted(people)):
        yield tuple(people[pid][s][0] for s in SIDES), images[4 * i : 4 * i + 4]


def download():
    print("MFIDDR", len(list(mfiddr(True))), flush=True)
    EYE.mkdir(parents=True, exist_ok=True)
    ranges = [(TAIL, SIZE)] + [(a, min(a + STEP, END)) for a in range(0, END, STEP)]
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(fetch_range, ranges))
    print("EyePACS", sum(1 for _ in eyepacs()))


if __name__ == "__main__":
    download()
