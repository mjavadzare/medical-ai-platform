"""Secondary geometric screen of pHash candidates in the clean IDRiD cohort."""

from functools import lru_cache

import cv2 as cv
import numpy as np
from PIL import Image

from modules.diabetic_retinopathy.evaluation.idrid import fingerprints
from modules.diabetic_retinopathy.preprocessing.review_pairs import count_inliers


def features(rgb, mirror):
    mask = cv.erode((rgb[:, :, 0] > 25).astype(np.uint8), np.ones((19, 19), np.uint8))
    mask[:10, :] = mask[-10:, :] = mask[:, :10] = mask[:, -10:] = 0
    green = cv.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(rgb[:, :, 1])
    if mirror:
        green, mask = cv.flip(green, 1), cv.flip(mask, 1)
    points, desc = cv.SIFT_create(contrastThreshold=0.012).detectAndCompute(green, mask)
    return np.array([k.pt for k in points], np.float32), desc


def screen(images):
    cv.setNumThreads(1)
    hashes = [fingerprints(Image.fromarray(im))[1] for im in images]

    @lru_cache(maxsize=128)
    def descriptors(i, mirror=False):
        return features(images[i], mirror)

    keep = np.ones(len(images), dtype=bool)
    counts = []
    for i, h in enumerate(hashes):
        for j, g in enumerate(hashes[:i]):
            if (h ^ g).bit_count() > 4:
                continue
            n = max(
                count_inliers(descriptors(i), descriptors(j, flip))
                for flip in (False, True)
            )
            counts.append(n)
            if n >= 10:
                keep[[i, j]] = False
    return keep, {
        "candidate_pairs": len(counts),
        "max_inliers": max(counts, default=0),
        "pairs_ge10": sum(n >= 10 for n in counts),
        "rows_in_pairs_ge10": int((~keep).sum()),
    }
