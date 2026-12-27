import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from modules.diabetic_retinopathy.datasets.factory import (
    create_datasets,
    validate_manifest,
)
from modules.diabetic_retinopathy.inference.preprocessing import (
    create_inference_transform,
)
from modules.diabetic_retinopathy.preprocessing.prepare_data import (
    METADATA,
    ROOT,
    apply_review,
    candidate_groups,
    conflict_summary,
    grouped_split,
    image_hashes,
)


def test_manifest_and_historical_leakage():
    df = pd.read_csv(METADATA)
    validate_manifest(df)
    assert not any(col.startswith("Unnamed") for col in df)
    assert df.file_path.str.startswith("data/raw/diabetic_retinopathy/").all()
    assert df.role.value_counts().to_dict() == {
        "primary": 3486,
        "redundant": 97,
        "review": 79,
    }
    primary = df[df.role == "primary"]
    assert primary.group_id.is_unique and primary.rgb_sha256.is_unique
    assert primary.split.value_counts().to_dict() == {
        "train": 2229,
        "val": 560,
        "test": 697,
    }
    assert primary.split.equals(primary.v1_split)
    assert df.group_id.nunique() == 3523
    copies = df.groupby("rgb_sha256")
    assert copies.size().gt(1).sum() == 123
    assert df.rgb_sha256.duplicated(False).sum() == 251
    assert df.label_conflict.equals(
        df.groupby("group_id").diagnosis.transform("nunique").gt(1)
    )
    assert df.label_conflict.equals(df.split.eq("review"))
    summary = conflict_summary(df)
    assert summary.kind.value_counts().to_dict() == {"exact": 29, "near": 6, "mixed": 2}
    assert summary.crosses_grade_2.sum() == 6
    comparisons = pd.read_csv(ROOT / "reports/data_audit/conflict_pairs.csv")
    assert len(comparisons) == 47
    assert comparisons.grade_conflict.sum() == 43
    assert (comparisons.grade_conflict & comparisons.same_file_bytes).sum() == 32
    assert comparisons.same_rgb.equals(comparisons.same_file_bytes)
    pd.testing.assert_frame_equal(
        summary.reset_index(drop=True),
        pd.read_csv(ROOT / "reports/data_audit/label_conflicts.csv"),
    )
    assert copies.legacy_split.nunique().gt(1).sum() == 58
    legacy_train = df.loc[df.legacy_split == "train", "rgb_sha256"]
    assert ((df.legacy_split == "test") & df.rgb_sha256.isin(legacy_train)).sum() == 31
    assert copies.split.nunique().max() == 1
    assert df.groupby("group_id").split.nunique().max() == 1
    pairs = pd.read_csv(ROOT / "reports/data_audit/near_pairs.csv")
    groups = df.set_index("id_code").group_id
    linked = pairs[pairs.linked]
    assert pairs.candidate.sum() == 139 and len(linked) == 12
    assert linked.id_a.map(groups).equals(linked.id_b.map(groups))
    rejected = pairs[pairs.verdict == "no_match"]
    assert len(rejected) == 127
    assert (rejected.id_a.map(groups) != rejected.id_b.map(groups)).all()
    review = pd.read_csv(ROOT / "reports/data_audit/near_pair_review.csv")
    rebuilt, _ = apply_review(df, pairs.drop(columns=["verdict", "linked"]), review)
    pd.testing.assert_frame_equal(df, rebuilt)
    with pytest.raises(ValueError, match="incomplete"):
        apply_review(df, pairs.drop(columns=["verdict", "linked"]), review.iloc[:-1])


def test_conflicts_and_redundant_rows_cannot_enter_training():
    df = pd.read_csv(METADATA)
    unsafe = df.copy()
    unsafe.loc[unsafe.label_conflict, "split"] = "train"
    with pytest.raises(ValueError, match="conflicting"):
        validate_manifest(unsafe)
    unsafe = df.copy()
    unsafe.loc[unsafe.role == "redundant", "role"] = "primary"
    with pytest.raises(ValueError, match="one primary"):
        validate_manifest(unsafe)


def test_checkpoint_uses_only_its_own_partitions():
    df = pd.read_csv(METADATA)
    spec = {"version": 1, "image_size": 224, "mean": [0.3] * 3, "std": [0.2] * 3}
    checkpoint = {"preprocessing": spec, "split_sha256": validate_manifest(df)}
    parts = create_datasets(METADATA, checkpoint=checkpoint)
    assert [len(ds) for ds in parts] == [2229, 560, 697]
    assert all(ds.dataframe.role.eq("primary").all() for ds in parts)
    checkpoint["split_sha256"] = (
        "4d6f0a58dcef6c5069748aaa29a730725896e9649dcfe73895b333df93510ca3"
    )
    replay = create_datasets(METADATA, checkpoint=checkpoint)
    assert [len(ds) for ds in replay] == [2343, 586, 733]
    assert all(
        ds.dataframe.split.eq(name).all()
        for ds, name in zip(replay, ("train", "val", "test"))
    )
    checkpoint["split_sha256"] = "unknown"
    with pytest.raises(ValueError, match="split"):
        create_datasets(METADATA, checkpoint=checkpoint)


@pytest.mark.parametrize("key", ["group_id", "rgb_sha256"])
def test_detects_cross_partition_leakage(key):
    df = pd.read_csv(METADATA)
    df.loc[df.split == "train", key] = df.loc[df.split == "test", key].iloc[0]
    with pytest.raises(ValueError, match="leakage"):
        validate_manifest(df)


def test_grouping_is_transitive_and_stable(tmp_path):
    image = Image.fromarray(
        np.random.default_rng(7).integers(0, 256, (224, 224, 3), dtype=np.uint8)
    )
    image.save(tmp_path / "a.png", compress_level=0)
    image.save(tmp_path / "b.png", compress_level=9)
    assert image_hashes(tmp_path / "a.png") == image_hashes(tmp_path / "b.png")
    df = pd.DataFrame(
        {
            "id_code": ["a", "b", "c", "d", "e"],
            "rgb_sha256": ["1", "1", "2", "3", "4"],
            "phash": ["00", "00", "0f", "ff", "ffff"],
            "file_path": ["a.png"] * 5,
        }
    )
    groups, pairs = candidate_groups(df, tmp_path)
    assert groups == ["a", "a", "a", "a", "e"]
    assert len(pairs) == 2
    frame = pd.read_csv(METADATA)
    frame["group_id"] = frame.v1_group_id
    assert grouped_split(frame).equals(
        grouped_split(frame.sample(frac=1, random_state=7)).sort_index()
    )


def test_train_only_normalization_and_checkpoint_replay(tmp_path):
    rows = []
    for idx, (name, value) in enumerate(
        [("train", 0), ("train", 102), ("val", 255), ("test", 204)]
    ):
        path = tmp_path / f"{idx}.png"
        Image.new("RGB", (224, 224), (value,) * 3).save(path)
        rows.append(
            {
                "id_code": str(idx),
                "file_path": str(path),
                "split": name,
                "group_id": str(idx),
                "diagnosis": idx,
                "rgb_sha256": image_hashes(path)[0],
            }
        )
    csv = tmp_path / "images.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    train, val, _ = create_datasets(csv)
    spec = train.preprocessing
    np.testing.assert_allclose(spec["mean"], [0.2] * 3)
    np.testing.assert_allclose(spec["std"], [0.2] * 3)
    transform = create_inference_transform(preprocessing=spec)
    with Image.open(rows[2]["file_path"]) as image:
        assert torch.equal(transform(image), val[0][0])
    checkpoint = {"preprocessing": spec, "split_sha256": train.split_sha256}
    _, replay, _ = create_datasets(csv, checkpoint=checkpoint)
    assert torch.equal(replay[0][0], val[0][0])
    with pytest.raises(ValueError, match="split"):
        create_datasets(csv, checkpoint={**checkpoint, "split_sha256": "wrong"})
    Image.new("RGB", (224, 224)).save(rows[2]["file_path"])
    with pytest.raises(ValueError, match="audited manifest"):
        replay[0]


def test_legacy_checkpoint_uses_original_partition():
    _, _, test = create_datasets(METADATA, checkpoint={})
    assert test.dataframe.legacy_split.eq("test").all()
    assert not test.dataframe.split.eq("test").all()
    assert test.split_sha256 is None


def test_checkpoint_resume_rejects_changed_manifest(tmp_path):
    from modules.diabetic_retinopathy.training.trainer import train_model

    model = torch.nn.Linear(2, 5)
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
    batch = [(torch.eye(2), torch.tensor([0, 1]))]
    metadata = {
        "model_name": "test",
        "split_sha256": "split-a",
        "preprocessing": {
            "version": 1,
            "image_size": 224,
            "mean": [0.2] * 3,
            "std": [0.1] * 3,
        },
    }
    args = {
        "model": model,
        "train_loader": batch,
        "val_loader": batch,
        "criterion": torch.nn.CrossEntropyLoss(),
        "optimizer": optimizer,
        "scheduler": scheduler,
        "device": "cpu",
        "num_epochs": 1,
        "checkpoint_path": tmp_path / "best.pth",
        "last_checkpoint_path": tmp_path / "last.pth",
        "log_path": tmp_path / "train.csv",
    }
    train_model(**args, metadata=metadata)
    for name in ("best.pth", "last.pth"):
        checkpoint = torch.load(tmp_path / name, weights_only=True)
        for key, value in metadata.items():
            assert checkpoint[key] == value
    train_model(**args, metadata=metadata)
    with pytest.raises(ValueError, match="Refusing to resume"):
        train_model(**args, metadata={**metadata, "split_sha256": "split-b"})
