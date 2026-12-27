import hashlib
from pathlib import Path

import pandas as pd

from modules.diabetic_retinopathy.datasets.dataset import (
    PROJECT_ROOT,
    RetinopathyDataset,
)
from modules.diabetic_retinopathy.inference.preprocessing import (
    checkpoint_preprocessing,
)
from modules.diabetic_retinopathy.transforms.transforms import (
    get_train_transforms,
    get_val_transforms,
)
from shared.preprocessing.statistics import get_mean_std_rgb


def split_fingerprint(df, columns):
    canonical = (
        df[columns].sort_values("id_code").to_csv(index=False, lineterminator="\n")
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def validate_manifest(df: pd.DataFrame) -> str:
    columns = ["id_code", "file_path", "diagnosis", "group_id", "rgb_sha256", "split"]
    reviewed = "role" in df or "v1_split" in df
    if reviewed:
        columns.extend(["role", "label_conflict"])
    if missing := set(columns).difference(df.columns):
        raise ValueError(f"Missing manifest columns: {sorted(missing)}")
    if (
        df[columns].isna().any().any()
        or not df.id_code.is_unique
        or not df.file_path.is_unique
    ):
        raise ValueError("Incomplete or duplicate manifest records")
    if (
        set(df.split) - ({"review"} if reviewed else set()) != {"train", "val", "test"}
        or not df.diagnosis.isin(range(5)).all()
    ):
        raise ValueError("Invalid partitions or labels")
    for key in ("group_id", "rgb_sha256"):
        if df.groupby(key).split.nunique().gt(1).any():
            raise ValueError(f"Data leakage across splits in {key}")
    if reviewed:
        groups = df.groupby("group_id")
        if df.groupby("rgb_sha256").group_id.nunique().gt(1).any():
            raise ValueError("Exact copies cannot be assigned different groups")
        conflict = groups.diagnosis.transform("nunique").gt(1)
        if not (
            df.label_conflict.eq(conflict).all()
            and df.split.eq("review").equals(conflict)
            and df.role.eq("review").equals(conflict)
        ):
            raise ValueError("Every conflicting group must remain in review")
        primary = ~conflict & df.id_code.eq(groups.id_code.transform("min"))
        if not df.role.isin(["primary", "redundant", "review"]).all() or not df.role.eq(
            "primary"
        ).equals(primary):
            raise ValueError("Expected one primary per unambiguous group")
        if "v1_split" in df and not df.split[primary].equals(df.v1_split[primary]):
            raise ValueError("Frozen partition changed")
    return split_fingerprint(df, columns)


def create_datasets(
    csv_path: str | Path,
    *,
    checkpoint: dict | None = None,
) -> tuple[RetinopathyDataset, RetinopathyDataset, RetinopathyDataset]:
    """New runs use the frozen grouped manifest. Replay legacy runs on their original rows."""
    df = pd.read_csv(
        csv_path, dtype={"id_code": str, "group_id": str, "rgb_sha256": str}
    )
    split_id = validate_manifest(df)
    if checkpoint is not None and "split_sha256" not in checkpoint:
        if "preprocessing" in checkpoint:
            raise ValueError("Missing split fingerprint")
        if "legacy_split" not in df or set(df.legacy_split) != {"train", "val", "test"}:
            raise ValueError("Missing or invalid legacy partitions")
        print("Legacy image-level split (known duplicate leakage)")
        frames = [df[df.legacy_split == name] for name in ("train", "val", "test")]
        split_id = None
    else:
        if checkpoint is not None and checkpoint["split_sha256"] != split_id:
            if not {"v1_group_id", "v1_split"}.issubset(df):
                raise ValueError("Checkpoint split does not match the dataset manifest")
            # Restore v1 only for checkpoints with the exact original fingerprint.
            df = df.assign(group_id=df.v1_group_id, split=df.v1_split).drop(
                columns=["role", "v1_split", "v1_group_id", "label_conflict"]
            )
            split_id = validate_manifest(df)
            if checkpoint["split_sha256"] != split_id:
                raise ValueError("Checkpoint split does not match the dataset manifest")
            print("Replaying grouped v1, including unresolved conflicts")
        elif "role" in df:
            df = df[df.role == "primary"]
        frames = [df[df.split == name] for name in ("train", "val", "test")]

    if checkpoint is None:
        mean, std = get_mean_std_rgb(frames[0], root=PROJECT_ROOT)
        spec = {
            "version": 1,
            "image_size": 224,
            "mean": mean.tolist(),
            "std": std.tolist(),
        }
    else:
        spec = checkpoint_preprocessing(checkpoint)

    train = get_train_transforms(spec["mean"], spec["std"], spec["image_size"])
    evaluation = get_val_transforms(spec["mean"], spec["std"], spec["image_size"])
    return tuple(
        RetinopathyDataset(part, transform, preprocessing=spec, split_sha256=split_id)
        for part, transform in zip(frames, (train, evaluation, evaluation))
    )
