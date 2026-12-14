"""Data-free checks of the consolidated command and its installed stage modules."""
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
def test_console_entry_point_declared():
    # The package supports Python 3.10, so avoid testing with tomllib there.
    text = (ROOT / "pyproject.toml").read_text()
    assert '[project.scripts]' in text
    assert 'euclid-defocus-pipeline = "euclid_defocus.pipeline:main"' in text

def test_command_help_outside_the_repository(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "euclid_defocus.pipeline", "--help"],
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stderr
    assert "--predictor-command" in result.stdout
    assert "--focus-types" in result.stdout


def test_packaged_stage_functions_are_importable():
    from euclid_defocus.pipeline import _script
    assert callable(_script("astrometry").process_single_image)
    assert callable(_script("gaia").process_single_file)
    assert callable(_script("master").process_single_detector)

def test_single_campaign_export_and_combine_keep_observation_order(tmp_path):
    import pickle
    import warnings
    import numpy as np
    import pandas as pd

    root = tmp_path / "flight"
    lv1 = root / "dbbuilder_raw_data/FLIGHT/LV1"
    images = lv1 / "fixture"
    images.mkdir(parents=True)
    (images / "fixture.fits").touch()  # Export/combine never open this file.
    data = tmp_path / "analysis"
    listing = data / "file_listing/full"
    listing.mkdir(parents=True)
    pd.DataFrame({
        "exposure_start": ["2025-01-01T00:00:00"] * 2,
        "nids_pos": [11, 11],
        "lv1_URL": ["/dbbuilder_raw_data/FLIGHT/LV1/fixture"] * 2,
        "lv1_filename": ["fixture.fits"] * 2,
        "test_id": [512, 513],
    }).to_csv(listing / "Focus_listing.csv", index=False)
    table = pd.DataFrame({
        "source_id": [1001, 1001],
        "test_id": [513, 512],
        "obs_id": [1, 0],
        "star_crop": [np.ones((2, 2)), np.full((2, 2), 2.)],
        "teff_closest": [5400., 5500.],
    })
    master = data / "Euclid_Master_tables/focus"
    master.mkdir(parents=True)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
        table.to_hdf(master / "master_table_detector_11_ext.h5", key="master_table")
    with (master / "master_table_detector_11_ext_metadata.pkl").open("wb") as stream:
        pickle.dump({"per_obs_row_map": {}, "filenames": [], "observation_index_info": {}}, stream)
    predictions = data / "Spread_predictions/focus"
    predictions.mkdir(parents=True)
    coeffs = np.arange(6).reshape(2, 3) + 10
    np.savez(
        predictions / "predicted_zernike_coeffs_nidspos_11_focus.npz",
        predicted_coeffs=coeffs, **{c: table[c].to_numpy() for c in ("source_id", "test_id", "obs_id")},
    )
    result = subprocess.run(
        [sys.executable, "-m", "euclid_defocus.pipeline", "--external-root", str(lv1),
         "--data-root", str(data), "--focus-types", "focus", "--stages", "export", "combine"],
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stderr
    dest = data / "Prediction_tables/focus/predictions_focus_combined.csv"
    combined = pd.read_csv(dest)
    assert list(combined["test_id"]) == [513, 512]
    assert list(combined["obs_id"]) == [1, 0]
    assert list(combined["pred_zernike_2_norm"]) == list(coeffs[:, 0])
    assert not (data / "Prediction_tables/finefocus").exists()
