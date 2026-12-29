import hashlib

import numpy as np
import pytest
from PIL import Image

from modules.diabetic_retinopathy.evaluation import tianjin


def test_cross_source_hit_removes_full_pair_and_preserves_order(tmp_path):
    rng = np.random.default_rng(55)
    files = []
    for i in range(6):
        path = tmp_path / f"{i}.png"
        Image.fromarray(rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)).save(path)
        files.append((path, "", hashlib.sha256(path.read_bytes()).hexdigest()))
    pairs = [((i, i + 1), files[2 * i : 2 * i + 2]) for i in range(3)]

    def image(i):
        return tianjin.deepdrid.rgb(files[i][0].read_bytes())

    refs = {"old": [tianjin.idrid.fingerprints(image(3))]}
    audit, entry, x = tianjin.screen(pairs, refs)
    assert audit["overlap"]["old"]["exact_pairs"] == 1
    assert entry["grades"].tolist() == [[0, 1], [2, 3]]
    assert entry["strict"].tolist() == [True, True]
    assert np.array_equal(x, np.stack([np.asarray(image(i)) for i in [0, 1, 4, 5]]))
    files[0][0].write_bytes(b"bad")
    with pytest.raises(ValueError, match="Unexpected image"):
        tianjin.screen(pairs, refs)
