import hashlib
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class RetinopathyDataset(Dataset):
    def __init__(
        self, dataframe, transform=None, *, preprocessing=None, split_sha256=None
    ):
        self.preprocessing = preprocessing
        self.split_sha256 = split_sha256
        self.dataframe = dataframe
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]

        image_path = PROJECT_ROOT / row["file_path"]
        with Image.open(image_path) as source:
            image = source.convert("RGB")

        if (
            "rgb_sha256" in row
            and hashlib.sha256(image.tobytes()).hexdigest() != row["rgb_sha256"]
        ):
            raise ValueError(f"Image differs from the audited manifest: {image_path}")
        label = row["diagnosis"]

        if self.transform:
            image = self.transform(image)

        return image, label
