"""Audit the local APTOS images and freeze duplicate-aware partitions."""

import hashlib
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from scipy.fft import dctn
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[3]
METADATA = ROOT / "data/processed/diabetic_retinopathy/image_metadata.csv"
RAW = Path("data/raw/diabetic_retinopathy")
FOLDERS = ("No_DR", "Mild", "Moderate", "Severe", "Proliferate_DR")
MAX_DISTANCE = 4
MIN_SIMILARITY = 0.5


def image_hashes(path: Path) -> tuple[str, str]:
    with Image.open(path) as source:
        if source.size != (224, 224):
            raise ValueError(f"Expected a 224x224 image at {path}")
        rgb = source.convert("RGB")
    # Compare decoded pixels so that PNG compression and metadata do not matter.
    digest = hashlib.sha256(rgb.tobytes()).hexdigest()
    gray = rgb.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    low = dctn(np.asarray(gray, dtype=float))[:8, :8]
    phash = np.packbits(low > np.median(low)).tobytes().hex()
    return digest, phash


def green_detail(path: Path) -> np.ndarray:
    """Suppress the shared field-of-view border and slow illumination changes."""
    with Image.open(path) as source:
        green = source.convert("RGB").getchannel("G").crop((40, 40, 184, 184))
    blurred = green.filter(ImageFilter.GaussianBlur(3))
    detail = np.asarray(green, dtype=np.float32) - np.asarray(blurred)
    return detail.ravel() / max(np.linalg.norm(detail), 1e-6)


def candidate_groups(
    df: pd.DataFrame, root: Path = ROOT
) -> tuple[list[str], pd.DataFrame]:
    """Reconstruct the broad v1 screen for comparison with the review."""
    representatives = df.sort_values("id_code").drop_duplicates("rgb_sha256")
    paths = dict(zip(representatives.id_code, representatives.file_path))
    features = {}

    def detail(name):
        if name not in features:
            features[name] = green_detail(root / paths[name])
        return features[name]

    seen = []
    pairs = []
    for row in representatives.itertuples():
        fingerprint = int(row.phash, 16)
        for other, previous in seen:
            distance = (fingerprint ^ previous).bit_count()
            if distance <= MAX_DISTANCE:
                similarity = float(detail(other) @ detail(row.id_code))
                linked = similarity >= MIN_SIMILARITY
                pairs.append(
                    (other, row.id_code, distance, round(similarity, 6), linked)
                )
        seen.append((row.id_code, fingerprint))

    candidates = pd.DataFrame(
        pairs, columns=["id_a", "id_b", "hamming_distance", "similarity", "candidate"]
    )
    return groups_from_links(df, candidates[candidates.candidate]), candidates


def groups_from_links(df: pd.DataFrame, links: pd.DataFrame) -> list[str]:
    """Join exact copies and only the supplied edges, including transitive matches."""
    ids = df.groupby("rgb_sha256").id_code.transform("min")
    parent = dict(zip(df.id_code, ids))

    def find(name):
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    for row in links.itertuples():
        a, b = find(row.id_a), find(row.id_b)
        parent[max(a, b)] = min(a, b)
    return [find(name) for name in df.id_code]


def apply_review(df, candidates, review):
    """Use the frozen review decisions. Fail closed on missing or unresolved pairs."""
    keys = ["id_a", "id_b"]
    pairs = candidates.merge(
        review[keys + ["verdict"]], on=keys, how="outer", validate="one_to_one"
    )
    if (
        pairs.candidate.isna().any()
        or not pairs.candidate.eq(pairs.verdict.notna()).all()
        or not pairs.verdict.dropna().isin(["likely_same_photo", "no_match"]).all()
    ):
        raise ValueError("Pair review is incomplete, stale or unresolved")
    pairs["linked"] = pairs.verdict.eq("likely_same_photo")
    result = df.copy()
    result["group_id"] = groups_from_links(df, pairs[pairs.linked])
    groups = result.groupby("group_id")
    if groups.v1_split.nunique().gt(1).any():
        raise ValueError("Reviewed group crosses frozen partitions")
    result["label_conflict"] = groups.diagnosis.transform("nunique").gt(1)
    result["split"] = result.v1_split.mask(result.label_conflict, "review")
    result["role"] = np.select(
        [result.label_conflict, result.id_code.eq(result.group_id)],
        ["review", "primary"],
        default="redundant",
    )
    return result, pairs


def conflict_summary(df):
    """One case per connected component. Copies do not constitute independent votes."""
    rows = []
    for group_id, group in df[df.label_conflict].groupby("group_id"):
        grades = sorted(group.diagnosis.unique())
        hashes = group.rgb_sha256.nunique()
        kind = "exact" if hashes == 1 else "near" if hashes == len(group) else "mixed"
        rows.append(
            {
                "group_id": group_id,
                "kind": kind,
                "files": len(group),
                "distinct_rgb": hashes,
                "grades": "|".join(map(str, grades)),
                "grade_span": grades[-1] - grades[0],
                "crosses_grade_2": grades[0] < 2 <= grades[-1],
                "records": "|".join(
                    f"{r.id_code}={r.diagnosis}"
                    for r in group.sort_values("id_code").itertuples()
                ),
                "v1_split": group.v1_split.iloc[0],
                "status": "pending_review",
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["crosses_grade_2", "grade_span", "group_id"], ascending=[False, False, True]
    )


def conflict_comparisons(df: pd.DataFrame, root: Path = ROOT) -> pd.DataFrame:
    """Compare all records directly, including exact aliases omitted by pHash screening."""
    rows = []
    for group_id, group in df[df.label_conflict].groupby("group_id"):
        for a, b in combinations(group.sort_values("id_code").itertuples(), 2):
            first, second = root / a.file_path, root / b.file_path
            with Image.open(first) as x, Image.open(second) as y:
                delta = np.abs(
                    np.asarray(x.convert("RGB"), dtype=np.int16)
                    - np.asarray(y.convert("RGB"), dtype=np.int16)
                )
            rows.append(
                {
                    "group_id": group_id,
                    "id_a": a.id_code,
                    "id_b": b.id_code,
                    "grade_a": a.diagnosis,
                    "grade_b": b.diagnosis,
                    "grade_conflict": a.diagnosis != b.diagnosis,
                    "same_file_bytes": first.read_bytes() == second.read_bytes(),
                    "same_rgb": not delta.any(),
                    "mean_abs_rgb_255": round(float(delta.mean()), 6),
                    "max_abs_rgb_255": int(delta.max()),
                }
            )
    return pd.DataFrame(rows)


def grouped_split(df: pd.DataFrame) -> pd.Series:
    """Hold out one fifth, then one fifth of the remainder, as in the original ratios."""

    def partition(frame):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=10)
        keep, holdout = next(cv.split(frame, frame.diagnosis, frame.group_id))
        return frame.iloc[keep], frame.iloc[holdout]

    development, test = partition(df.sort_values("id_code"))
    train, val = partition(development)
    split = pd.Series(index=df.index, dtype="str")
    for name, part in zip(("train", "val", "test"), (train, val, test)):
        if set(part.diagnosis) != set(df.diagnosis):
            raise ValueError(f"Missing class in {name}")
        split.loc[part.index] = name
    return split


def main():
    columns = ["id_code", "height", "width", "diagnosis", "blur_score", "brightness"]
    previous = pd.read_csv(METADATA, dtype={"id_code": str})
    df = previous[columns].copy()
    labels = pd.read_csv(ROOT / RAW / "train.csv", dtype={"id_code": str})
    check = df.merge(
        labels[["id_code", "diagnosis"]],
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if not check["_merge"].eq("both").all() or not df.diagnosis.isin(range(5)).all():
        raise ValueError("Metadata and train.csv do not match")
    df["file_path"] = [
        (RAW / FOLDERS[row.diagnosis] / f"{row.id_code}.png").as_posix()
        for row in df.itertuples()
    ]
    df["rgb_sha256"], df["phash"] = zip(*(image_hashes(ROOT / p) for p in df.file_path))
    if not df.rgb_sha256.equals(previous.rgb_sha256):
        raise ValueError("Image content changed since the pair review")
    reports = ROOT / "reports/data_audit"
    review = pd.read_csv(reports / "near_pair_review.csv")
    df["v1_group_id"], candidates = candidate_groups(df)
    # Never reshuffle the holdout when removing false links or excluding rows.
    df["v1_split"] = previous.v1_split
    df["legacy_split"] = previous.legacy_split
    if not df.v1_group_id.equals(previous.v1_group_id):
        raise ValueError("Candidate groups differ from the reviewed version")
    df, pairs = apply_review(df, candidates, review)
    audit = df[df.group_id.duplicated(keep=False)].sort_values(["group_id", "id_code"])
    audit[
        [
            "id_code",
            "diagnosis",
            "rgb_sha256",
            "group_id",
            "label_conflict",
            "legacy_split",
            "v1_split",
            "split",
            "role",
        ]
    ].to_csv(reports / "duplicates.csv", index=False)
    conflict_summary(df).to_csv(reports / "label_conflicts.csv", index=False)
    conflict_comparisons(df).to_csv(reports / "conflict_pairs.csv", index=False)
    pairs.to_csv(reports / "near_pairs.csv", index=False)
    df.to_csv(METADATA, index=False)
    primary = df[df.role == "primary"]
    print(pd.crosstab(primary.split, primary.diagnosis, margins=True))
    print(df.role.value_counts())
    print(f"{pairs.linked.sum()} reviewed links, {df.group_id.nunique()} groups")


if __name__ == "__main__":
    main()
