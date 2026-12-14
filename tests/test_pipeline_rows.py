"""Prediction rows must retain observation identity across export and inference."""

import numpy as np
import pandas as pd
import pytest

from euclid_defocus.pipeline import _export, _prediction, _prediction_path, _psf_path


def test_prediction_rejects_reordered_observations(tmp_path):
    table = pd.DataFrame({
        'source_id': [1001, 1001],
        'test_id': [512, 513],
        'obs_id': [0, 1],
        'star_crop': [np.ones((2, 2)), np.full((2, 2), 2.)],
        'teff_closest': [5400., 5400.],
    })
    _export(tmp_path, 'focus', 11, table)
    with np.load(_psf_path(tmp_path, 'focus', 11), allow_pickle=True) as psf:
        assert psf['test_id'].tolist() == [512, 513]
    path = _prediction_path(tmp_path, 'focus', 11)
    path.parent.mkdir(parents=True)
    np.savez_compressed(path, predicted_coeffs=np.arange(6).reshape(2, 3),
                        source_id=table['source_id'].to_numpy(),
                        test_id=table['test_id'].to_numpy()[::-1],
                        obs_id=table['obs_id'].to_numpy())
    with pytest.raises(ValueError, match='test_id differs'):
        _prediction(tmp_path, 'focus', 11, table)


def test_prediction_rejects_missing_observation(tmp_path):
    table = pd.DataFrame({
        'source_id': [1001, 1002], 'test_id': [512, 512], 'obs_id': [0, 0],
        'star_crop': [np.ones((2, 2)), np.ones((2, 2))],
        'teff_closest': [5000., 5500.],
    })
    path = _prediction_path(tmp_path, 'focus', 11)
    path.parent.mkdir(parents=True)
    np.savez_compressed(path, predicted_coeffs=np.arange(3).reshape(1, 3))
    with pytest.raises(ValueError, match='predicted_coeffs shape'):
        _prediction(tmp_path, 'focus', 11, table)
