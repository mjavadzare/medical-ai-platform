import pytest
import torch

from modules.diabetic_retinopathy.training import multiview_data as data


def test_train_screen_removes_all_views_and_preserves_internal_candidates():
    keys = [(str(i), 255 << (i * 8)) for i in range(20)]
    keys[4] = keys[0]
    keys[17] = ("near", keys[16][1] ^ 15)
    bank = [keys[8], ("similar", keys[12][1] ^ 15)]
    keep, audit = data.screen(keys, bank)
    assert keep.tolist() == [False, False, False, False, True]
    assert audit["exact_rows_cross"] == 1 and audit["exact_rows_internal"] == 2
    with pytest.raises(ValueError):
        data.screen(keys[:-1], bank)


def test_patient_counts_do_not_mix_eyes():
    result = data.counts(torch.tensor([[0, 0], [1, 4], [3, 2]]))
    assert result["patient_grades"] == [1, 0, 0, 1, 1]
    assert result["eye_grades"] == [2, 1, 1, 1, 1]
    assert result["discordant"] == 2
