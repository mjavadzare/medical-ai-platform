from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def get_mean_std_rgb(df: pd.DataFrame, root: Path = Path(".")):
    """
    Calculate per-channel mean and standard deviation of RGB images.

    The images are read using Pillow, converted to RGB,
    and normalized from the range [0, 255] to [0, 1] before
    calculating the statistics.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing image file paths.
        The DataFrame must contain a ``file_path`` column.

    root : Path
        Base directory for relative paths.

    Returns
    -------
    mean : numpy.ndarray
        Mean pixel value for the R, G, and B channels.
        Values are in the range [0, 1].

    std : numpy.ndarray
        Standard deviation of pixel values for the R, G, and B
        channels. Values are in the range [0, 1].

    Raises
    ------
    OSError
        If an image cannot be read from the specified file path.

    Notes
    -----
    The statistics are calculated across all pixels from all
    images in the provided DataFrame.

    For model training, these statistics should generally be
    calculated using only the training dataset to avoid data leakage.
    """

    sum_rgb = np.zeros(3)
    sum_sq_rgb = np.zeros(3)
    pixel_count = 0

    for file in df["file_path"]:

        with Image.open(root / file) as source:
            img = np.asarray(source.convert("RGB"))

        # Normalize to [0, 1]
        img = img.astype(np.float64) / 255.0

        sum_rgb += img.sum(axis=(0, 1))
        sum_sq_rgb += (img ** 2).sum(axis=(0, 1))

        height, width, _ = img.shape
        pixel_count += height * width

    mean = sum_rgb / pixel_count

    std = np.sqrt(
        (sum_sq_rgb / pixel_count) - (mean ** 2)
    )

    return mean, std
